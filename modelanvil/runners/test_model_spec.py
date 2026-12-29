"""Describe-a-model specs: reading a paragraph, checking edits and planning the build."""
import json
import re
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.runners import model_spec
from modelanvil.runners.training import hf_runtime


SMALL = {'name': 'SmolLM2-135M-Instruct', 'parameters': 135_000_000}
LARGE = {'name': 'SmolLM2-1.7B-Instruct', 'parameters': 1_710_000_000}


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
        self.assertEqual({a['field'] for a in result['assumptions']}, {'language'})
        self.assertEqual((result['spec']['parameters'], result['spec']['device'], result['spec']['latency_ms']), (None, None, None))

    def test_an_unclear_description_leaves_the_job_unset(self):
        result = model_spec.draft('Help me with customers')
        self.assertIsNone(result['spec']['task'])
        self.assertIn('task', {a['field'] for a in result['assumptions']})
        self.assertIsNone(model_spec.plan(result['spec']))
        self.assertEqual(model_spec.validate(result['spec']), result['spec'])

    def test_only_places_and_sizes_count_as_requests(self):
        for text in ('Sort phone and cloud bills into paid and unpaid', 'Sort 5 million rapid API reports into bug and other',
                     'Sort handy tips into home and garden'):
            with self.subTest(text=text):
                spec = model_spec.draft(text)['spec']
                self.assertEqual((spec['device'], spec['parameters']), (None, None))
        for text, device in (('Sort notes into a and b on my phone', 'phone'), ('Sort notes into a and b in the browser', 'browser'),
                             ('Sort notes into a and b on our own server', 'server'), ('Notizen sortieren: a, b, auf dem Handy', 'phone'),
                             ('למיין פתקים: א, ב, על טלפון', 'phone')):
            with self.subTest(text=text):
                self.assertEqual(model_spec.draft(text)['spec']['device'], device)

    def test_hebrew_script_sets_language(self):
        result = model_spec.draft('מודל שממיין פניות לקוחות לחיוב, תקלות ואחר')
        self.assertEqual(result['spec']['language'], 'Hebrew')
        self.assertEqual(result['spec']['task'], 'classification')
        self.assertIn('labels', {a['field'] for a in result['assumptions']})

    def test_a_language_or_place_after_the_list_is_not_a_label(self):
        for text, labels in (('מודל של 300M שממיין פניות: חיוב, תקלות, אחר, בעברית, על טלפון', ['חיוב', 'תקלות', 'אחר']),
                             ('Tickets sortieren: Rechnung, Fehler, auf Deutsch, auf dem Handy', ['Rechnung', 'Fehler']),
                             ('Clasificar tickets: facturas, errores, en español, en un teléfono', ['facturas', 'errores']),
                             ('Sort messages by language: Hebrew, English, German', ['Hebrew', 'English', 'German'])):
            with self.subTest(text=text):
                self.assertEqual(model_spec.draft(text)['spec']['labels'], labels)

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
        for change in ({'task': 'poetry'}, {'parameters': 0}, {'device': 'toaster'}, {'labels': ['only']},
                       {'examples': 7}, {'name': '---'}, {'name': 'x' * 49}, {'name': 'a\nb'}, {'latency_ms': 0}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                model_spec.validate(self.base(**change))


    def test_a_name_can_be_in_any_language_and_apps_get_one_that_fits_an_address(self):
        for name in ('מיון פניות', 'דוא"ל', 'Größe prüfen', 'Support Sorter 2', 'support-sorter'):
            self.assertEqual(model_spec.validate(self.base(name=f' \u200f{name} '))['name'], name)
        hebrew = {'description': 'מודל שממיין פניות', 'task': 'classification'}
        for name, spec, expected in (('support-sorter', {}, 'support-sorter'), ('Support Sorter 2', {}, 'support-sorter-2'), ('Größe prüfen', {}, 'grosse-prufen'),
                                     ('מיון פניות', hebrew, 'classification'), ('מיון v2', hebrew, 'classification'),
                                     ('מיון', {'description': 'Sort support tickets', 'task': 'classification'}, 'sort-support-tickets'), ('מיון', {}, 'model')):
            with self.subTest(name=name):
                self.assertEqual(model_spec.app_name(name, spec), expected)


class PlanTests(SimpleTestCase):
    def test_plan_uses_the_advisor_and_writes_a_teacher_brief(self):
        spec = model_spec.draft('A 300M model that triages tickets into billing, bugs and other, in Hebrew, on a phone')['spec']
        plan = model_spec.plan(spec, {'device': 'cpu', 'memory_bytes': 16 * 1024**3}, SMALL)
        self.assertEqual(plan['base_model']['name'], 'SmolLM2-135M-Instruct')
        self.assertEqual(plan['advice']['backend'], 'cpu')
        self.assertEqual([s['id'] for s in plan['steps']], ['test', 'approve', 'write', 'train', 'evaluate', 'package', 'deploy'])
        self.assertEqual([s['id'] for s in plan['steps'] if not s['automatic']], ['approve'])
        brief = plan['teacher_brief']
        self.assertEqual(brief['mode'], 'assistant')
        self.assertIn('billing, bugs, other', brief['rules'])
        self.assertIn('Hebrew', brief['rules'])

    def rows(self, text, base):
        plan = model_spec.plan(model_spec.draft(text)['spec'], {}, base)
        return plan, {row['code']: row for row in plan['comparison']}

    def test_a_300m_phone_request_shows_the_real_model_and_place(self):
        for base in (SMALL, LARGE):
            with self.subTest(base=base['name']):
                plan, rows = self.rows('A 300M model that sorts tickets into billing, bugs and other on a phone, in under 100 ms', base)
                self.assertEqual((rows['model_size']['status'], rows['model_size']['requested'], rows['model_size']['actual']),
                                 ('different', 300_000_000, base['parameters']))
                self.assertIn(base['name'], rows['model_size']['text'])
                self.assertEqual((rows['device']['status'], rows['device']['requested'], rows['device']['actual']), ('different', 'phone', 'this_computer'))
                self.assertIn('run on this computer', rows['device']['text'])
                self.assertEqual((rows['response_time']['status'], rows['response_time']['requested']), ('not_measured', 100))
                self.assertEqual([row['code'] for row in model_spec.differences(plan)], ['model_size', 'device'])
                self.assertIn(base['name'], next(s for s in plan['steps'] if s['id'] == 'train')['detail'])
                self.assertNotIn('phone', ' '.join(s['title'] + s['detail'] for s in plan['steps']))

    def test_requests_the_build_meets_are_not_differences(self):
        for text, base in (('A 135M model that sorts notes into a and b on my laptop', SMALL), ('A 1.7B model that sorts notes into a and b, offline', LARGE)):
            with self.subTest(text=text), override_settings(MODELANVIL_DESKTOP=True):
                plan, rows = self.rows(text, base)
                self.assertEqual({row['status'] for row in rows.values()}, {'met'})
                self.assertEqual(model_spec.differences(plan), [])
        self.assertEqual(self.rows('Sort notes into a and b', SMALL)[0]['comparison'], [])

    def test_a_server_request_is_met_only_where_modelanvil_is_a_server(self):
        text = 'Sort notes into a and b on our server'
        for desktop, status in ((True, 'different'), (False, 'met')):
            with self.subTest(desktop=desktop), override_settings(MODELANVIL_DESKTOP=desktop):
                self.assertEqual(self.rows(text, LARGE)[1]['device']['status'], status)
                self.assertNotEqual(self.rows('Sort notes into a and b on my laptop', LARGE)[1]['device']['status'], status)

    def test_only_sorting_and_checks_are_supported(self):
        self.assertEqual([task for task in model_spec.TASKS if not model_spec.is_preview(task)], ['classification', 'guardrail'])
        for text, level in (('Sort notes into a and b', 'supported'), ('Flag messages that share a password', 'supported'),
                            ('Extract the invoice number, date and total from emails', 'preview'), ('Answer questions about our policy', 'preview')):
            with self.subTest(text=text):
                plan, _ = self.rows(text, SMALL)
                self.assertEqual(plan['support']['level'], level)
                steps = {step['id']: step for step in plan['steps']}
                self.assertEqual('A build never puts a preview live' in steps['deploy']['detail'], level == 'preview')
                self.assertEqual('no score or verdict' in steps['evaluate']['detail'], level == 'preview')

    def test_one_setting_makes_extraction_supported(self):
        with patch.object(model_spec, 'SUPPORTED_JOBS', (*model_spec.SUPPORTED_JOBS, 'extraction')):
            plan, _ = self.rows('Extract the invoice number, date and total from emails', SMALL)
        self.assertEqual(plan['support'], {'level': 'supported', 'reason': ''})

    def test_the_language_notice_follows_the_recorded_evidence(self):
        spec = model_spec.draft('Sort notes into a and b')['spec']
        self.assertEqual(model_spec.plan(spec, {}, SMALL)['language']['level'], 'weak')
        for name in ('Hebrew', 'Spanish', 'Klingon'):
            with self.subTest(name=name):
                evidence = model_spec.plan({**spec, 'language': name}, {}, SMALL)['language']
                self.assertEqual((evidence['language'], evidence['level']), (name, 'not_tested'))
                self.assertIn('English only', evidence['note'])

    def test_the_language_notice_says_how_long_a_message_can_be(self):
        report = json.loads((Path(__file__).resolve().parents[2] / 'docs/engineering/language-evidence/token-counts.json').read_text())
        self.assertEqual(report['limit'], hf_runtime.LIMITS['sequence_tokens'])
        for language, counted in report['languages'].items():
            with self.subTest(language=language):
                evidence = model_spec.language_evidence(language.lower())
                self.assertLessEqual(evidence['message_characters'], counted['characters_that_fit'])
                self.assertIn(f'about {evidence["message_characters"]} characters', evidence['note'])
        self.assertIsNone(model_spec.language_evidence('Klingon')['message_characters'])

    def test_the_four_language_cases_are_complete(self):
        data = json.loads((Path(__file__).resolve().parents[2] / 'docs/engineering/language-evidence/support-sorting.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(len(data['cases']), 30)
        self.assertEqual({case['label'] for case in data['cases']}, set(data['labels']))
        for language in data['checked_by']:
            texts = {case['text'][language].strip() for case in data['cases']}
            self.assertEqual(len(texts - {''}), len(data['cases']), language)

    def test_the_recorded_answers_give_the_published_scores(self):
        from modelanvil.builds.pipeline import scorer_config
        from modelanvil.core.decision_report import judge
        from modelanvil.runners.task_metrics import score
        docs = Path(__file__).resolve().parents[2] / 'docs/engineering'
        page = (docs / 'language-evidence.md').read_text(encoding='utf-8')
        cases, recorded = (json.loads((docs / 'language-evidence' / name).read_text(encoding='utf-8')) for name in ('support-sorting.json', 'build-answers.json'))
        labels = {case['id']: case['label'] for case in cases['cases']}
        self.assertEqual(recorded['case_ids'], list(labels))
        config = scorer_config({'metric': 'label', 'labels': cases['labels']})
        published = lambda row: [cell.strip() for cell in re.search(rf'^\| {re.escape(row)} \|(.*)\|$', page, re.M)[1].split('|')]  # noqa: E731
        for column, (language, build) in enumerate(recorded['builds'].items()):
            if 'answers' not in build:
                self.assertEqual((language, published('40 messages: trained model right')[column]), ('Hebrew', 'Not run'))
                continue
            with self.subTest(language=language):
                right = {side: [score(answer, label, 'label', config)[1] for answer, label in zip(answers, labels.values(), strict=True)]
                         for side, answers in build['answers'].items()}
                judged = judge(right['trained'], right['base'])
                self.assertEqual([str(sum(right['trained'])), str(sum(right['base'])), f'{judged["wins"]} / {judged["losses"]}', judged['outcome'].capitalize()],
                                 [published(row)[column] for row in ('40 messages: trained model right', '40 messages: base model right',
                                                                     'Right only with the trained model / only with the base model', 'Shared rule on the 40 messages')])

    def test_plan_counts_training_and_blind_cases_apart(self):
        spec = model_spec.draft('Sort tickets into billing, bugs and other')['spec']
        self.assertEqual((spec['examples'], spec['test_cases']), (48, 30))
        plan = model_spec.plan(spec, {}, SMALL)
        self.assertEqual({k: plan['writing'][k] for k in ('examples', 'training', 'test')}, {'examples': 78, 'training': 48, 'test': 30})
        details = {step['id']: step['detail'] for step in plan['steps']}
        self.assertIn('writes 30 English test cases first', details['test'])
        self.assertIn('This takes about 5 to 10 minutes', details['test'])
        self.assertIn('writes 48 varied examples to train on', details['write'])
        self.assertEqual(plan['writing']['test_minutes'], [5.0, 10.0])
        fewer = model_spec.plan({**spec, 'examples': 24}, {}, SMALL)['writing']['minutes']
        self.assertLess(fewer[1], plan['writing']['minutes'][1])
        with self.assertRaises(ValueError):
            model_spec.validate({**spec, 'test_cases': 10})

    def test_a_short_writing_time_is_still_a_range(self):
        spec = model_spec.draft('Sort tickets into billing, bugs and other')['spec']
        write = next(step for step in model_spec.plan(spec, {}, SMALL, pace=0.1)['steps'] if step['id'] == 'write')['detail']
        self.assertIn('about 1 to 2 minutes', write)

    def test_a_spec_saved_without_a_test_count_still_loads(self):
        spec = model_spec.draft('Sort tickets into billing, bugs and other')['spec']
        old = {k: v for k, v in spec.items() if k != 'test_cases'}
        self.assertEqual(model_spec.validate(old)['test_cases'], 30)
        self.assertEqual(model_spec.plan(old, {}, SMALL)['writing']['test'], 30)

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


class ExampleTests(SimpleTestCase):
    """Every example the app offers, in every language, must be buildable exactly as written."""
    messages = (Path(settings.BASE_DIR) / 'web/src/i18n/messages/areas/describe.ts').read_text(encoding='utf-8')
    languages = ('English', 'Hebrew', 'Spanish', 'German')
    labels = {'tickets': 3, 'reviews': 3, 'refund': 2}

    def test_each_example_plans_without_an_unmet_request(self):
        offered = re.search(r'DESCRIPTION_EXAMPLES = \[(.*?)\]', (Path(settings.BASE_DIR) / 'web/src/api/model-spec.ts').read_text()).group(1)
        self.assertEqual(set(re.findall(r"'(\w+)'", offered)), set(self.labels))
        for key, count in self.labels.items():
            row = re.search(rf"'describe\.example\.{key}': \[(.*)\],", self.messages).group(1)
            texts = re.findall(r"'((?:[^'\\]|\\.)*)'", row)
            self.assertEqual(len(texts), 4)
            for language, text in zip(self.languages, texts, strict=True):
                for base in (SMALL, LARGE):
                    with self.subTest(key=key, language=language, base=base['name']):
                        drafted = model_spec.draft(text)
                        spec = drafted['spec']
                        self.assertEqual((spec['task'], spec['language'], len(spec['labels'])), ('classification', language, count))
                        self.assertLessEqual({a['field'] for a in drafted['assumptions']}, {'language'})
                        self.assertEqual((spec['parameters'], spec['device'], spec['latency_ms']), (None, None, None))
                        plan = model_spec.plan(spec, {}, base)
                        self.assertEqual((plan['comparison'], plan['support']['level']), ([], 'supported'))

    def test_every_language_with_evidence_has_its_words_in_the_app(self):
        for language in model_spec.LANGUAGE_EVIDENCE:
            self.assertIn(f"'describe.evidenceNote.{language}'", self.messages)
        screen = (Path(__file__).resolve().parents[2] / 'web/src/components/models/DescribeModel.tsx').read_text()
        listed = screen.split('RECORDED_LANGUAGES = new Set([')[1].split(']')[0]
        self.assertEqual({name.strip(" '") for name in listed.split(',')}, set(model_spec.LANGUAGE_EVIDENCE))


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
        self.assertEqual(response.data['plan']['comparison'], [])
        edited = {**response.data['spec'], 'labels': ['urgent', 'normal', 'spam']}
        response = self.client.post('/api/v1/model-specs/draft/', {'spec': edited}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertIn('urgent, normal, spam', response.data['plan']['teacher_brief']['rules'])

    def test_the_app_marks_previews_from_the_one_setting(self):
        jobs = lambda: self.client.post('/api/v1/model-specs/draft/', {'description': 'Help me with customers'}, format='json').data['preview_jobs']  # noqa: E731
        self.assertEqual(jobs(), ['extraction', 'chat'])
        with patch.object(model_spec, 'SUPPORTED_JOBS', (*model_spec.SUPPORTED_JOBS, 'extraction')):
            self.assertEqual(jobs(), ['chat'])

    def test_an_unclear_job_is_asked_not_planned(self):
        response = self.client.post('/api/v1/model-specs/draft/', {'description': 'Help me with customers'}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual((response.data['spec']['task'], response.data['plan']), (None, None))
        chosen = {**response.data['spec'], 'task': 'classification', 'labels': ['refund', 'other']}
        response = self.client.post('/api/v1/model-specs/draft/', {'spec': chosen}, format='json')
        self.assertEqual(response.data['spec']['metric'], 'label')
        self.assertEqual(response.data['plan']['support']['level'], 'supported')

    def test_rejects_bad_requests(self):
        for body in ({}, {'description': 'Sort emails into a and b', 'spec': {}}, {'description': 'short'}, {'spec': {'task': 'x'}}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post('/api/v1/model-specs/draft/', body, format='json').status_code, 400)

    def test_viewers_cannot_draft(self):
        self.assertEqual(self.viewer.post('/api/v1/model-specs/draft/', {'description': 'Sort emails into a and b'}, format='json').status_code, 403)

    def test_requires_sign_in(self):
        self.assertIn(APIClient().post('/api/v1/model-specs/draft/', {'description': 'Sort emails into a and b'}, format='json').status_code, (401, 403))
