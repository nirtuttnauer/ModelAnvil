"""OpenAI-compatible apps can call local chat without sending ModelAnvil-only shapes."""
import uuid

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.openai_compat import MAX_TOKENS, normalize


class NormalizeTests(SimpleTestCase):
    def test_neutral_fields_and_text_parts_are_accepted(self):
        body, notes = normalize({'model': 'm', 'n': 1, 'top_p': 1, 'presence_penalty': 0, 'frequency_penalty': 0.0, 'stop': None,
            'logprobs': False, 'user': 'editor', 'response_format': {'type': 'text'},
            'messages': [{'role': 'developer', 'content': 'Be brief.'},
                         {'role': 'user', 'name': 'nir', 'content': [{'type': 'text', 'text': 'Hello'}, {'type': 'text', 'text': 'there'}]}]})
        self.assertEqual(body, {'model': 'm', 'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hello\nthere'}]})
        self.assertEqual(notes, ['user ignored'])

    def test_values_that_would_change_the_answer_are_refused(self):
        for field, value in (('top_p', 0.9), ('n', 2), ('presence_penalty', 0.5), ('logprobs', True), ('top_p', True)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                normalize({'model': 'm', 'messages': [], field: value})
        with self.assertRaisesRegex(ValueError, 'Stop'):
            normalize({'stop': ['\n']})
        with self.assertRaisesRegex(ValueError, 'text responses'):
            normalize({'response_format': {'type': 'json_object'}})
        with self.assertRaisesRegex(ValueError, 'text content'):
            normalize({'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}]})

    def test_token_limits_are_aliased_and_lowered_with_a_note(self):
        body, notes = normalize({'max_completion_tokens': 4096})
        self.assertEqual(body, {'max_tokens': MAX_TOKENS})
        self.assertEqual(notes, [f'max_tokens 4096 lowered to {MAX_TOKENS}'])
        self.assertEqual(normalize({'max_tokens': 64})[0], {'max_tokens': 64})
        self.assertEqual(normalize({'max_tokens': None})[0], {})
        with self.assertRaisesRegex(ValueError, 'two different'):
            normalize({'max_tokens': 10, 'max_completion_tokens': 20})

    def test_unknown_fields_still_reach_strict_validation(self):
        self.assertEqual(normalize({'seed': 3, 'surprise': 1})[0], {'seed': 3, 'surprise': 1})


@override_settings(ALLOWED_HOSTS=['testserver'])
class CompletionEndpointTests(TestCase):
    def setUp(self):
        tenant = Tenant.objects.create(slug='compat', name='Compat')
        team = Team.objects.create(tenant_id=tenant.pk, name='team', slug='team')
        project = Project.objects.create(tenant_id=tenant.pk, team=team, name='one', slug='one')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name='editor', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')

    def post(self, **extra):
        body = {'model': str(uuid.uuid4()), 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Hi'}]}], **extra}
        return self.client.post('/api/v1/inference/chat/completions', body, format='json')

    def test_editor_style_request_passes_validation(self):
        # Validation passes; the random model then does not exist in this project.
        self.assertEqual(self.post(n=1, top_p=1, max_tokens=4096, user='x').status_code, 404)

    def test_result_changing_options_are_refused(self):
        response = self.post(top_p=0.5)
        self.assertEqual(response.status_code, 400)
        self.assertIn('top_p', str(response.content))
        self.assertEqual(self.post(surprise=True).status_code, 400)
