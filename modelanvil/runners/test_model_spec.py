"""Describe-a-model specs: reading a paragraph, checking edits and planning the build."""
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.runners import model_spec


class DraftTests(SimpleTestCase):
    def test_reads_task_labels_language_size_and_device(self):
        result = model_spec.draft('A 300M model that triages my support tickets into billing, bugs and other, in Hebrew, and runs on a phone')
        spec = result['spec']
        self.assertEqual(spec['task'], 'classification')
        self.assertEqual(spec['labels'], ['billing', 'bugs', 'other'])
        self.assertEqual(spec['language'], 'Hebrew')
        self.assertEqual(spec['parameters'], 300_000_000)
        self.assertEqual(spec['device'], 'phone')
        self.assertEqual(spec['metric'], 'label')
        self.assertEqual(result['assumptions'], [])

    def test_extraction_fields_and_json_metric(self):
        spec = model_spec.draft('Extract the invoice number, date and total from emails as JSON')['spec']
        self.assertEqual(spec['task'], 'extraction')
        self.assertEqual(spec['labels'], ['invoice number', 'date', 'total'])
        self.assertEqual(spec['metric'], 'json_match')

    def test_guardrail_gets_default_labels(self):
        spec = model_spec.draft('Flag messages that ask for medical diagnoses')['spec']
        self.assertEqual(spec['task'], 'guardrail')
        self.assertEqual(spec['labels'], ['allowed', 'violation'])

    def test_colon_list_size_in_billions_and_latency(self):
        spec = model_spec.draft('A 1.5B model for routing chat intents: billing, refund, cancel, other. Answers in under 200 ms in the browser')['spec']
        self.assertEqual(spec['labels'], ['billing', 'refund', 'cancel', 'other'])
        self.assertEqual(spec['parameters'], 1_500_000_000)
        self.assertEqual(spec['latency_ms'], 200)
        self.assertEqual(spec['device'], 'browser')

    def test_guesses_are_listed_as_assumptions(self):
        result = model_spec.draft('Answer questions about our return policy for customers')
        self.assertEqual(result['spec']['task'], 'chat')
        self.assertEqual({a['field'] for a in result['assumptions']}, {'task', 'language', 'device', 'parameters'})

    def test_hebrew_script_sets_language(self):
        result = model_spec.draft('מודל שממיין פניות לקוחות לחיוב, תקלות ואחר')
        self.assertEqual(result['spec']['language'], 'Hebrew')
        self.assertEqual(result['spec']['task'], 'classification')
        self.assertIn('labels', {a['field'] for a in result['assumptions']})

    def test_rejects_unusable_descriptions(self):
        for value in ('', 'short', None, 'x' * 2001):
            with self.assertRaises(ValueError):
                model_spec.draft(value)


class ValidateTests(SimpleTestCase):
    def base(self, **change):
        return {**model_spec.draft('Sort emails into urgent and not urgent')['spec'], **change}

    def test_accepts_its_own_draft(self):
        self.assertEqual(model_spec.validate(self.base()), self.base())

    def test_rejects_bad_edits(self):
        for change in ({'task': 'poetry'}, {'parameters': 10}, {'device': 'toaster'}, {'labels': ['only']},
                       {'examples': 7}, {'name': 'Bad Name'}, {'latency_ms': 0}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                model_spec.validate(self.base(**change))


class PlanTests(SimpleTestCase):
    def test_plan_uses_the_advisor_and_writes_a_teacher_brief(self):
        spec = model_spec.draft('A 300M model that triages tickets into billing, bugs and other, in Hebrew, on a phone')['spec']
        plan = model_spec.plan(spec, {'device': 'cpu', 'memory_bytes': 16 * 1024**3})
        self.assertEqual(plan['base_model']['name'], 'Qwen2.5-0.5B-Instruct')
        self.assertEqual(plan['advice']['backend'], 'cpu')
        self.assertEqual([s['id'] for s in plan['steps']], ['write', 'hold_out', 'approve', 'train', 'evaluate', 'package', 'deploy'])
        self.assertEqual([s['id'] for s in plan['steps'] if not s['automatic']], ['approve'])
        brief = plan['teacher_brief']
        self.assertEqual(brief['mode'], 'assistant')
        self.assertIn('billing, bugs, other', brief['rules'])
        self.assertIn('Hebrew', brief['rules'])

    def test_plan_counts_training_and_blind_cases_apart(self):
        spec = model_spec.draft('Sort tickets into billing, bugs and other')['spec']
        self.assertEqual((spec['examples'], spec['test_cases']), (48, 30))
        plan = model_spec.plan(spec, {})
        self.assertEqual({k: plan['writing'][k] for k in ('examples', 'training', 'test')}, {'examples': 78, 'training': 48, 'test': 30})
        write = next(step for step in plan['steps'] if step['id'] == 'write')['detail']
        self.assertIn('78 varied English examples: 48 to train on and 30 for the blind test', write)
        fewer = model_spec.plan({**spec, 'examples': 24}, {})['writing']['minutes']
        self.assertLess(fewer[1], plan['writing']['minutes'][1])
        with self.assertRaises(ValueError):
            model_spec.validate({**spec, 'test_cases': 10})

    def test_a_spec_saved_without_a_test_count_still_loads(self):
        spec = model_spec.draft('Sort tickets into billing, bugs and other')['spec']
        old = {k: v for k, v in spec.items() if k != 'test_cases'}
        self.assertEqual(model_spec.validate(old)['test_cases'], 30)
        self.assertEqual(model_spec.plan(old, {})['writing']['test'], 30)

    def test_plan_names_the_model_it_will_really_train(self):
        spec = model_spec.draft('A 300M model that triages tickets into billing, bugs and other, in Hebrew, on a phone')['spec']
        plan = model_spec.plan(spec, {}, {'name': 'SmolLM2-135M-Instruct', 'parameters': 135_000_000})
        self.assertEqual(plan['base_model']['name'], 'SmolLM2-135M-Instruct')
        self.assertEqual(plan['suggested_model']['name'], 'Qwen2.5-0.5B-Instruct')
        self.assertIn('SmolLM2-135M-Instruct', next(s for s in plan['steps'] if s['id'] == 'train')['detail'])

    def test_reads_fields_after_pull(self):
        for text in ('Pull the invoice number, total and due date out of supplier emails as JSON',
                     'Pull out the invoice number, total and due date from supplier emails'):
            with self.subTest(text=text):
                spec = model_spec.draft(text)['spec']
                self.assertEqual((spec['task'], spec['labels']), ('extraction', ['invoice number', 'total', 'due date']))

    def test_pull_and_out_of_inside_other_descriptions(self):
        for text, labels in (('Sort GitHub pull requests into bug, feature and question', ['bug', 'feature', 'question']),
                             ('Sort orders into shipped, delayed and out of stock', ['shipped', 'delayed', 'out of stock'])):
            with self.subTest(text=text):
                self.assertEqual(model_spec.draft(text)['spec']['labels'], labels)

    def test_warns_when_too_big_for_the_device(self):
        spec = model_spec.draft('A 7B model that sorts reviews into good and bad on a phone')['spec']
        self.assertTrue(any('large for a phone' in w for w in model_spec.plan(spec)['warnings']))


@override_settings(ALLOWED_HOSTS=['testserver'])
class DraftApiTests(TestCase):
    def setUp(self):
        reset_context()
        tenant = Tenant.objects.create(name='Specs', slug='specs')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        viewer_secret, viewer_hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='viewer', role=Role.VIEWER, secret_hash=viewer_hashed)
        self.viewer = APIClient()
        self.viewer.credentials(HTTP_AUTHORIZATION=f'Bearer {viewer_secret}')

    def test_draft_then_replan_an_edit(self):
        response = self.client.post('/api/v1/model-specs/draft/', {'description': 'Sort emails into urgent and not urgent'}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data['spec']['labels'], ['urgent', 'not urgent'])
        self.assertFalse(response.data['compute']['available'])
        self.assertEqual(response.data['plan']['base_model']['name'], 'SmolLM2-135M-Instruct')
        edited = {**response.data['spec'], 'labels': ['urgent', 'normal', 'spam']}
        response = self.client.post('/api/v1/model-specs/draft/', {'spec': edited}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertIn('urgent, normal, spam', response.data['plan']['teacher_brief']['rules'])

    def test_rejects_bad_requests(self):
        for body in ({}, {'description': 'Sort emails into a and b', 'spec': {}}, {'description': 'short'}, {'spec': {'task': 'x'}}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post('/api/v1/model-specs/draft/', body, format='json').status_code, 400)

    def test_viewers_cannot_draft(self):
        self.assertEqual(self.viewer.post('/api/v1/model-specs/draft/', {'description': 'Sort emails into a and b'}, format='json').status_code, 403)

    def test_requires_sign_in(self):
        self.assertIn(APIClient().post('/api/v1/model-specs/draft/', {'description': 'Sort emails into a and b'}, format='json').status_code, (401, 403))
