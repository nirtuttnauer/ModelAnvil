"""The reviewed list of terms, and what is said about a model that is not on it."""
from datetime import date
from types import SimpleNamespace

from django.test import SimpleTestCase

from modelanvil.runners import model_terms, opencode


class ModelTermsTests(SimpleTestCase):
    def test_every_entry_has_a_link_a_day_and_a_plain_answer(self):
        for name, entry in model_terms.REVIEWED.items():
            for free in (name.endswith('-free'), False):
                with self.subTest(name=name, free=free):
                    terms = model_terms.opencode(f'opencode/{name}', free=free)
                    self.assertTrue(terms['reviewed'])
                    self.assertTrue(entry['license_link'].startswith('https://') and terms['link'].startswith('https://'))
                    self.assertLessEqual(date.fromisoformat(terms['checked_on']), date.today())
                    for question in ('open', 'learns_from_prompts', 'limits_training'):
                        self.assertIn(terms[question], ('yes', 'no', 'unknown'))

    def test_a_name_never_makes_a_model_open(self):
        for name in ('deepseek-v9', 'qwen9-max', 'llama-9', 'kimi-k9-free', 'gpt-oss-9'):
            terms = model_terms.opencode(f'opencode/{name}')
            self.assertEqual((terms['reviewed'], terms['open'], terms['license'], terms['checked_on']), (False, 'unknown', '', None))

    def test_the_services_own_terms_hold_for_every_model_it_sells(self):
        for name in ('deepseek-v4-pro', 'never-heard-of'):
            terms = model_terms.opencode(f'opencode/{name}')
            self.assertEqual((terms['limits_training'], terms['link']), ('yes', 'https://opencode.ai/legal/terms-of-service'))
        self.assertEqual(model_terms.opencode('opencode/deepseek-v4.1-flash-free', free=True)['learns_from_prompts'], 'yes')
        self.assertEqual(model_terms.opencode('opencode/kimi-k3')['learns_from_prompts'], 'no')
        self.assertEqual(model_terms.opencode('opencode-go/kimi-k3')['learns_from_prompts'], 'unknown')

    def test_a_listed_model_the_service_now_describes_differently_is_flagged(self):
        same, other = (model_terms.opencode('opencode/kimi-k3', says_open=said) for said in (True, False))
        self.assertTrue(same['reviewed'])
        self.assertEqual((other['reviewed'], other['changed'], other['open']), (False, True, 'unknown'))

    def test_another_provider_is_unknown(self):
        self.assertEqual(model_terms.connected({'endpoint': 'https://api.provider.example/v1/chat/completions', 'model': 'kimi-k3'}), model_terms.unknown())
        self.assertTrue(model_terms.connected({'endpoint': opencode.ENDPOINT, 'model': 'opencode/kimi-k3'})['reviewed'])

    def test_a_local_model_goes_by_the_license_somebody_recorded(self):
        def terms(license='', evidence='apache-2.0', **metadata):
            return model_terms.local(SimpleNamespace(metadata={**metadata, **({'license_expression': license} if license else {})}, license_evidence=evidence))
        self.assertEqual((terms('MIT')['license'], terms('MIT')['limits_training']), ('MIT License', 'no'))
        self.assertEqual((terms('gemma')['license'], terms('gemma')['reviewed'], terms('gemma')['limits_training']), ('gemma', False, 'unknown'))
        self.assertEqual(terms()['license'], '')
        self.assertEqual(terms(evidence='Apache-2.0', managed_local=True)['license'], 'Apache License 2.0')
