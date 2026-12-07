"""Opt-in capture of chat completions, reviewed into training examples."""
from django.test import TransactionTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.api import test_external_chat
from modelanvil.identity.models import ApiKey, Role, generate_api_key
from modelanvil.runners import traffic_capture
from modelanvil.runners.models import CapturedExchange, ChatExample

PATH = '/api/v1/captured-exchanges/'


@override_settings(ALLOWED_HOSTS=['testserver'], DEBUG=True)
class TrafficCaptureTests(TransactionTestCase):
    # Reuse the external-provider fixture: a real local HTTP endpoint that streams "hello".
    setUp = test_external_chat.ExternalChatTests.setUp
    enable = test_external_chat.ExternalChatTests.enable

    def complete(self, **headers):
        response = self.client.post('/api/v1/inference/chat/completions', self.body, format='json', **headers)
        self.assertEqual(response.status_code, 200, response.content)
        return response

    def test_nothing_is_recorded_until_capture_is_on_for_that_model(self):
        self.enable()
        self.complete()
        self.assertEqual(CapturedExchange.all_objects.count(), 0)
        self.assertEqual(self.client.put(PATH + 'settings/', {'enabled': True, 'model_ids': []}, format='json').status_code, 400)
        self.assertEqual(self.client.put(PATH + 'settings/', {'enabled': True, 'model_ids': ['other-model']}, format='json').status_code, 200)
        self.complete()
        self.assertEqual(CapturedExchange.all_objects.count(), 0)

    def test_capture_review_keep_dismiss_and_clear(self):
        self.enable()
        saved = self.client.put(PATH + 'settings/', {'enabled': True, 'model_ids': [self.target['id']]}, format='json')
        self.assertEqual(saved.status_code, 200, saved.content)
        self.assertTrue(saved.data['enabled'])
        self.complete(); self.complete(); self.complete(HTTP_X_MODELANVIL_CAPTURE='off')
        rows = self.client.get(PATH + '?status=new').data['results']
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['messages'], [{'role': 'user', 'content': 'a'}])
        self.assertEqual(rows[0]['reply'], 'hello')
        self.assertEqual(rows[0]['model_name'], 'Selected compatible provider')

        kept = self.client.post(f"{PATH}{rows[0]['exchange_id']}/keep/", {'reply': 'Hello there.'}, format='json')
        self.assertEqual(kept.status_code, 200, kept.content)
        example = ChatExample.all_objects.get(example_id=kept.data['example_id'])
        self.assertEqual(example.messages[-1], {'role': 'assistant', 'content': 'Hello there.'})
        self.assertTrue(example.edited)
        self.assertEqual(self.client.post(f"{PATH}{rows[1]['exchange_id']}/dismiss/").data['status'], 'dismissed')
        self.assertEqual(self.client.get(PATH + 'settings/').data['counts'], {'new': 0, 'kept': 1, 'dismissed': 1})

        self.assertEqual(self.client.post(PATH + 'clear/').data['deleted'], 1)
        self.assertEqual(list(CapturedExchange.all_objects.values_list('status', flat=True)), ['kept'])

    def test_other_projects_and_viewers_cannot_touch_captures(self):
        self.enable()
        self.client.put(PATH + 'settings/', {'enabled': True, 'model_ids': [self.target['id']]}, format='json')
        self.complete()
        row = CapturedExchange.all_objects.get()
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.other, name='other', role=Role.ADMIN, secret_hash=hashed)
        other = APIClient(); other.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        self.assertEqual(other.get(PATH).data['results'], [])
        self.assertEqual(other.post(f'{PATH}{row.exchange_id}/keep/').status_code, 404)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name='viewer', role=Role.VIEWER, secret_hash=hashed)
        viewer = APIClient(); viewer.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        self.assertEqual(len(viewer.get(PATH).data['results']), 1)
        self.assertEqual(viewer.post(f'{PATH}{row.exchange_id}/keep/').status_code, 403)
        self.assertEqual(viewer.put(PATH + 'settings/', {'enabled': False, 'model_ids': []}, format='json').status_code, 403)
        self.assertEqual(self.client.post(PATH, {}, format='json').status_code, 405)

    def test_oldest_unreviewed_rows_are_trimmed_past_the_cap(self):
        self.enable()
        self.client.put(PATH + 'settings/', {'enabled': True, 'model_ids': [self.target['id']]}, format='json')
        original = traffic_capture.MAX_CAPTURED
        traffic_capture.MAX_CAPTURED = 2
        self.addCleanup(setattr, traffic_capture, 'MAX_CAPTURED', original)
        for _ in range(3):
            self.complete()
        self.assertEqual(CapturedExchange.all_objects.count(), 2)
