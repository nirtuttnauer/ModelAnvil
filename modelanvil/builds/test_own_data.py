"""Builds from the person's own rows: reading, checking and splitting them, and the whole way from a CSV to a scorecard."""
import csv
import io
import json
import logging
import re
import tempfile
import time
import uuid
from collections import Counter
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.agent_access import tools
from modelanvil.artifacts.models import DatasetRevision, LineageEdge
from modelanvil.builds import asking, fixed_tests, needs, own_data, pipeline, progress, source_rows, teacher
from modelanvil.builds.steps import train as train_step
from modelanvil.data import copies
from modelanvil.data.dataset_health import health_report
from modelanvil.data.test_copies import SENTENCES, framed
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.tests import fake_chat
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.data import row_sources
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import training_allowance

LABELS = ('billing', 'bugs', 'other')


def message(n):
    """A message that shares too few words with any other to be a near-copy."""
    return f'alpha{n} beta{n} gamma{n} please'


def row(n, answer, **extra):
    return {'row': n, 'id': f'id-{n}', 'input': message(n), 'answer': answer, 'group': f'g{n}', 'reserved': False, 'conversation': False, **extra}


def teacher_words(text):
    return tuple(re.findall(r'\w+', text.lower()))


def rows(count, labels=LABELS):
    return [row(n, labels[n % len(labels)]) for n in range(1, count + 1)]


def prepared(items, test=()):
    """A prepared manifest as the importer writes it, from (message, answer) pairs."""
    made = [{'sample_id': str(uuid.uuid5(uuid.NAMESPACE_URL, str(n))), 'source_group_id': f'g{n}', 'provenance': {'source_record_key': f'example/{n}'},
             'blocks': [{'type': 'text', 'role': 'user', 'text': text}, {'type': 'text', 'role': 'assistant', 'text': answer}]}
            for n, (text, answer) in enumerate(items, 1)]
    return {'rows': made, 'split_manifest': {'train': [], 'validation': [], 'test': [made[n - 1]['sample_id'] for n in test]}}


def spec_for(labels=LABELS, task='classification', **extra):
    return model_spec.validate({'name': 'sort', 'description': 'Sort support tickets', 'task': task, 'labels': list(labels), 'language': 'English', **extra})


class SplitTests(SimpleTestCase):
    def test_sizes(self):
        for count, tested in ((20, 9), (40, 18), (200, 30), (1000, 30)):
            with self.subTest(count=count):
                train, test, unused = own_data.split_rows(rows(count))
                self.assertGreaterEqual(len(test), tested)
                self.assertLessEqual(len(test), 30)
                self.assertEqual((len(train) + len(test), unused), (count, []))
                self.assertEqual({r['answer'] for r in test}, set(LABELS))
                for label, n in Counter(r['answer'] for r in test).items():
                    self.assertLessEqual(2 * n, sum(r['answer'] == label for r in rows(count)))

    def test_a_very_rare_label_is_trained_on_and_tested_once(self):
        items = rows(200) + [row(201, 'legal'), row(202, 'legal')]
        train, test, _ = own_data.split_rows(items)
        self.assertEqual(sum(r['answer'] == 'legal' for r in test), 1)
        self.assertEqual(sum(r['answer'] == 'legal' for r in train), 1)
        train, test, _ = own_data.split_rows([*rows(200), row(201, 'legal')])
        self.assertIn('legal', {r['answer'] for r in train})
        self.assertNotIn('legal', {r['answer'] for r in test})

    def test_groups_never_cross_the_split(self):
        for size in (2, 7, 25):
            items = [{**r, 'group': f'customer{r["row"] // size}'} for r in rows(300)]
            with self.subTest(size=size):
                train, test, _ = own_data.split_rows(items)
                self.assertGreaterEqual(len(test), 30)
                self.assertFalse({r['group'] for r in train} & {r['group'] for r in test})

    def test_the_same_rows_and_seed_split_the_same_way(self):
        first, again = own_data.split_rows(rows(200)), own_data.split_rows(json.loads(json.dumps(rows(200))))
        self.assertEqual(first, again)
        self.assertNotEqual(first[1], own_data.split_rows(rows(200), seed='another')[1])

    def test_rows_of_the_datasets_own_test_split_are_never_trained_on(self):
        items = [{**r, 'reserved': r['row'] <= 12} for r in rows(200)]
        train, test, _ = own_data.split_rows(items)
        self.assertFalse(any(r['reserved'] for r in train))
        self.assertEqual((len(test), sum(r['reserved'] for r in test)), (30, 12))
        train, test, unused = own_data.split_rows([{**r, 'reserved': r['row'] <= 150} for r in rows(200)])
        self.assertEqual((len(train), len(test), len(unused)), (50, 100, 50))

    def test_a_reworded_copy_is_removed_and_counted(self):
        items = [(message(n), LABELS[n % 3]) for n in range(200)]
        items += [('please alpha7 beta7 gamma7 today', LABELS[1]), (message(8).upper() + '!', LABELS[2])]
        seen = own_data.examine(prepared(items), spec_for())
        self.assertEqual([(r['row'], r['copy_of']) for r in seen['dropped']['copy']], [(201, 8), (202, 9)])
        self.assertEqual(seen['split']['dropped'], {'copy': 2})
        for tested in seen['test']:
            for learned in seen['train']:
                self.assertLess(copies.similarity(tested['input'], learned['input']), copies.NEAR_COPY)

    def test_the_same_sentence_with_another_greeting_or_ending_is_never_learned_and_tested(self):
        items = framed(122)
        made = prepared([(text, LABELS[SENTENCES.index(sentence) % 3]) for text, sentence in items])
        seen = own_data.examine(made, spec_for())
        said = {n: sentence for n, (_, sentence) in enumerate(items, start=1)}
        self.assertTrue(seen['test'])
        self.assertFalse({said[r['row']] for r in seen['test']} & {said[r['row']] for r in seen['train']})
        # The test is small because the file holds few different messages, and the person is told so before the start.
        self.assertIn('small_test', {item['code'] for item in own_data.checks(seen, spec_for())})
        # The check of the file counts the same copies.
        health = health_report(list(enumerate(made['rows'], start=1)))
        self.assertEqual(health['fixable']['near_duplicates'], [r['row'] for r in seen['dropped']['copy']])

    def test_a_row_that_asks_a_test_case_with_another_greeting_is_not_trained_on(self):
        train = [row(n, 'bugs') for n in range(20)] + [{**row(20, 'bugs'), 'input': 'Hello! The save button does not react'}]
        self.assertEqual(own_data.repeating(train, ['The save button does not react. It has been like this for two days']), {20})

    def test_counts_add_up_to_the_file(self):
        items = [(message(n), LABELS[n % 3]) for n in range(100)] + [(message(1), 'bugs'), (message(500), ''), (message(501), 'spam'), ('word ' * 200, 'bugs'),
                                                                     (message(502), 'bugs'), (message(502), 'other')]
        manifest = {**prepared(items), 'dropped': [{'sample_id': 'gone', 'reasons': ['duplicate.exact']}]}
        split = own_data.examine(manifest, spec_for())['split']
        self.assertEqual(split['dropped'], {'no_answer': 1, 'unknown_label': 1, 'too_long': 1, 'contradiction': 2, 'copy': 1, 'removed_before': 1})
        self.assertEqual(split['train'] + split['test'] + sum(split['dropped'].values()), split['file_rows'])
        self.assertEqual(split['file_rows'], 107)

    def test_the_teacher_is_asked_only_for_what_is_missing(self):
        full = own_data.examine(prepared([(message(n), LABELS[n % 3]) for n in range(200)]), spec_for())
        self.assertEqual((full['fill'], full['split']['teacher'], full['split']['test']), ({}, 0, 30))
        items = [(message(n), LABELS[n % 2]) for n in range(200)] + [(message(300 + n), 'other') for n in range(4)]
        short = own_data.examine(prepared(items), spec_for())
        self.assertEqual(short['fill'], {'other': 8 - sum(r['answer'] == 'other' for r in short['train'])})


class JobAndLabelTests(SimpleTestCase):
    def job(self, answers):
        return own_data.suggest_job([row(n, answer) for n, answer in enumerate(answers)])

    def test_each_job_is_recognised(self):
        self.assertEqual(self.job(['billing', 'bugs', 'other'] * 5)['task'], 'classification')
        for pair in (['yes', 'no'], ['Allowed', 'Violation'], ['כן', 'לא'], ['Sí', 'No'], ['Ja', 'Nein']):
            self.assertEqual(self.job(pair * 5)['task'], 'guardrail', pair)
        found = self.job([json.dumps({'order': n, 'date': None}) for n in range(9)])
        self.assertEqual((found['task'], found['labels']), ('extraction', ['order', 'date']))
        self.assertEqual(self.job([f'You can change setting {n} under your account page.' for n in range(9)])['task'], 'chat')

    def test_an_unclear_file_asks(self):
        for answers in (['a', 'b'], ['same'] * 20, ['{"a": 1}'] * 5 + ['billing'] * 5, [f'word{n}' for n in range(20)]):
            found = self.job(answers)
            self.assertEqual((found['task'], found['labels']), (None, []), answers)
            self.assertTrue(found['reason'])
        drafted = own_data.fit_spec(model_spec.draft('Sort support tickets into billing and bugs'), prepared([(message(n), f'word{n}') for n in range(20)]))
        self.assertIsNone(drafted['spec']['task'])

    def test_labels_that_differ_only_in_spacing_or_capitals_are_offered_as_a_merge(self):
        table = own_data.label_table([row(n, a) for n, a in enumerate(['Billing'] * 5 + ['billing'] * 2 + ['tech support'] * 3 + ['Tech-Support', 'A', 'A-'])])
        self.assertEqual([(m['into'], m['labels'], m['rows']) for m in table['merges']], [('Billing', ['billing'], 2), ('tech support', ['Tech-Support'], 1)])
        self.assertEqual({item['label']: item['count'] for item in table['labels']}['Billing'], 5)

    def test_hebrew_and_accented_labels(self):
        key = own_data.label_key
        self.assertEqual(key('חיוב '), key('\u200fחיוב'))
        self.assertEqual(key('שירות  לקוחות'), key('שירות לקוחות'))
        self.assertNotEqual(key('חיוב'), key('חיובי'))
        self.assertEqual(key('Facturación'), key('facturacio\u0301n'))
        self.assertNotEqual(key('año'), key('ano'))

    def test_the_file_fills_the_spec_and_keeps_a_real_disagreement(self):
        items = prepared([(message(n), ('Billing', 'Bugs')[n % 2]) for n in range(40)])
        def fitted(text):
            return own_data.fit_spec(model_spec.draft(text), items)['spec']
        self.assertEqual(fitted('Help me with my support tickets')['labels'], ['Billing', 'Bugs'])
        self.assertEqual(fitted('Sort support tickets into billing and bugs')['labels'], ['Billing', 'Bugs'])  # the file's spelling
        spec = fitted('Sort support tickets into billing and refunds')
        self.assertEqual(spec['labels'], ['billing', 'refunds'])
        differs = own_data.label_difference(own_data.rows_of(items), spec)
        self.assertEqual([item['label'] for item in differs['only_in_examples']], ['Billing', 'Bugs'])
        hebrew = prepared([(f'שלום מספר{n} עולם{n} בית{n}', ('חיוב', 'תקלה')[n % 2]) for n in range(20)])
        self.assertEqual(own_data.fit_spec(model_spec.draft('Sort support tickets for us'), hebrew)['spec']['language'], 'Hebrew')


class CheckTests(SimpleTestCase):
    base = [(message(n), LABELS[n % 3]) for n in range(150)]

    def found(self, extra=(), spec=None, items=None):
        spec = spec or spec_for()
        return {item['code']: item for item in own_data.checks(own_data.examine(prepared([*(self.base if items is None else items), *extra]), spec), spec)}

    def test_clean_rows_have_no_problems(self):
        self.assertEqual(self.found(), {})

    def test_each_check_finds_its_planted_problem(self):
        planted = {
            'too_long': [('word ' * 200, 'bugs')],
            'copy': [(message(3) + ' now', 'bugs')],
            'contradiction': [(message(900), 'bugs'), (message(900), 'other')],
            'private_details': [('write to sam@example.com about lamps', 'bugs')],
            'no_answer': [(message(901), ' ')],
            'unknown_label': [(message(902), 'spam')],
            'similar_labels': [(message(903), 'Billing')],
        }
        for code, extra in planted.items():
            with self.subTest(code=code):
                item = self.found(extra)[code]
                self.assertEqual(item['count'], len(extra))
                self.assertEqual(item['rows'][0], 151)
                self.assertTrue(item['examples'] and item['message'])
                self.assertIn(item['action']['kind'], ('exclude', 'merge'))

    def test_problems_without_rows_to_remove(self):
        few = [(message(n), LABELS[n % 2]) for n in range(150)] + [(message(500), 'other')]
        self.assertEqual(self.found(items=few)['short_labels']['action'], {'kind': 'add_rows'})
        self.assertEqual(self.found(items=self.base[:30])['small_test']['count'], 15)
        self.assertEqual(self.found(items=self.base[:4])['too_few_rows']['severity'], 'blocking')
        self.assertIn('one_sided', self.found(items=[(message(n), 'bugs' if n % 10 else 'other') for n in range(200)], spec=spec_for(('bugs', 'other'))))
        many = [(message(n), f'label {chr(97 + n % 14)}') for n in range(140)]
        item = self.found(items=many, spec=spec_for(()))['too_many_labels']
        self.assertEqual((item['severity'], item['count']), ('blocking', 14))
        self.assertIn('14 labels and a build can hold 12', item['message'])
        long = 'a very long label ' * 10
        item = self.found([(message(904), long)], spec=spec_for(()))['long_labels']
        self.assertEqual((item['severity'], item['count'], item['rows']), ('blocking', 1, [151]))
        empty = self.found(items=[(message(n), '') for n in range(20)])
        self.assertEqual((list(empty), empty['no_answers']['severity'], empty['no_answers']['count']), (['no_answers'], 'blocking', 20))

    def test_problems_of_the_whole_file_show_rows_too(self):
        def rows(code, items, labels=LABELS):
            item = self.found(items=items, spec=spec_for(labels))[code]
            self.assertIn(item['action']['kind'], ('add_rows', 'replace'))
            return [(shown['row'], shown['answer']) for shown in item['examples']]
        few = [(message(n), LABELS[n % 2]) for n in range(150)] + [(message(500), 'other')]
        self.assertEqual(rows('short_labels', few), [(151, 'other')])
        self.assertEqual(rows('too_few_rows', self.base[:4])[0][0], 1)
        self.assertEqual(rows('too_few_rows', [(message(n), 'spam') for n in range(4)])[0], (1, 'spam'))  # none can be used, so the file's own rows
        self.assertTrue(rows('small_test', self.base[:30]))
        self.assertEqual({answer for _, answer in rows('one_sided', [(message(n), 'bugs' if n % 10 else 'other') for n in range(200)], ('bugs', 'other'))}, {'bugs'})
        many = [(message(n), f'label {chr(97 + n % 13)}') for n in range(130)] + [(message(131), 'seldom')]
        self.assertEqual(rows('too_many_labels', many, ())[0], (131, 'seldom'))
        self.assertTrue(rows('long_labels', [*self.base, (message(904), 'a very long label ' * 10)], ()))
        self.assertTrue(rows('no_answers', [(message(n), '') for n in range(20)]))

    def test_a_conversation_is_left_out(self):
        manifest = prepared(self.base)
        manifest['rows'][4]['blocks'] += [{'type': 'text', 'role': 'user', 'text': 'and one more thing'}, {'type': 'text', 'role': 'assistant', 'text': 'bugs'}]
        found = own_data.checks(own_data.examine(manifest, spec_for()), spec_for())
        self.assertEqual([(item['code'], item['count'], item['rows']) for item in found], [('conversation', 1, [5])])

    def test_contradicting_rows_come_side_by_side(self):
        pair = self.found([(message(900), 'bugs'), (message(900), 'other')])['contradiction']
        self.assertEqual([[shown['answer'] for shown in group] for group in pair['examples']], [['bugs', 'other']])
        self.assertEqual(pair['action'], {'kind': 'exclude', 'rows': [151, 152]})

    def test_a_thousand_rows_are_checked_quickly(self):
        items = [(f'{message(n)} ' + ' '.join(f'w{(n * k) % 997}' for k in range(1, 15)), LABELS[n % 3]) for n in range(1000)]
        started = time.monotonic()
        own_data.view(prepared(items), spec_for())
        self.assertLess(time.monotonic() - started, 10)


class FillTests(SimpleTestCase):
    brief = {'mode': 'label', 'task': 'Sort tickets', 'rules': '', 'labels': list(LABELS), 'language': 'English', 'count': 5, 'test': 0, 'wanted': {'bugs': 3, 'other': 2}}

    def test_only_the_missing_rows_are_written(self):
        kept = [e for e in teacher.write_examples(self.brief, fake_chat())['examples'] if e['status'] == 'verified']
        self.assertEqual(Counter(e['target'] for e in kept), {'bugs': 3, 'other': 2})

    def test_a_near_copy_of_the_persons_row_is_thrown_away_without_showing_it(self):
        secret, asked, replies = 'my lamp zebra broke yesterday evening', [], iter(['my lamp zebra broke yesterday'] * 2)
        def chat(messages, *args):
            asked.append(json.dumps(messages))
            if 'write the one message they send' in messages[0]['content']:
                return next(replies, None) or fake_chat()(messages, *args)
            return fake_chat()(messages, *args)
        examples = teacher.write_examples(self.brief, chat, taken=lambda: [secret])['examples']
        self.assertEqual(examples[0]['status'], 'repeat')
        self.assertFalse([e for e in examples if e['status'] == 'verified' and copies.similarity(e['input'], secret) >= copies.NEAR_COPY])
        self.assertNotIn(secret, ''.join(asked))


def as_csv(items, headers=('Ticket', 'Team')):
    out = io.StringIO()
    csv.writer(out).writerows([headers, *items])
    return out.getvalue()


@override_settings(ALLOWED_HOSTS=['testserver'])
class OwnBuildTests(TestCase):
    """From an uploaded file to a scorecard. Uploads, checks, splits and datasets are real; only the models are stand-ins."""

    def setUp(self):
        reset_context(); self.addCleanup(reset_context)
        storage = tempfile.TemporaryDirectory(); self.addCleanup(storage.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': storage.name})
        override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(name='Own', slug='own')
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Own', slug='own')
        self.project = self.new_project('own')
        self.client = self.client_for(self.project)
        training_allowance(self.tenant.pk, allow_new=True)
        self.items = [(message(n), LABELS[n % 3]) for n in range(200)]
        # What a build needs from the computer has its own tests (test_needs.py), and one here.
        self.check_start = pipeline.check_start
        for module, name, value in ((pipeline, 'check_start', []), (needs, 'wait_for_disk', None)):
            patcher = patch.object(module, name, return_value=value)
            patcher.start(); self.addCleanup(patcher.stop)

    def new_project(self, slug):
        return Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name=slug, slug=slug)

    def client_for(self, project, role=Role.ENGINEER):
        secret, hashed = generate_api_key()
        key = ApiKey.objects.create(tenant=self.tenant, project=project, name='key', role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(project.pk))
        client.key = key
        return client

    def context(self):
        return asking.context_for(ModelBuild(agent_key=self.client.key, project=self.project, host='testserver'))

    def upload(self, content=None, fmt='csv', name='tickets', **extra):
        columns = {'message_column': 'Ticket', 'answer_column': 'Team'} if fmt == 'csv' else {}
        return tools.upload_dataset(self.context(), {'name': name, 'content': content or as_csv(self.items), 'format': fmt, 'test_percent': 0, **columns, **extra})['revision']

    def post(self, path, body, status=200):
        response = self.client.post(f'/api/v1/{path}/', body, format='json')
        self.assertEqual(response.status_code, status, response.content.decode()[:800])
        return response.json()

    def start(self, revision, **extra):
        return self.post('model-builds', {'description': 'Sort support tickets for our team', 'dataset_revision': revision, 'review': 'skip', **extra}, 201)

    def run_build(self, build_id, chats, until='completed'):
        """Drive the build with stand-in models; the trained one knows the labels only from the rows it was trained on."""
        self.asked, self.learned, self.trained_on = [], {}, None

        def answer(model):
            def chat(messages, *args):
                self.asked.append((model, json.dumps(messages, ensure_ascii=False)))
                return chats[model](messages, *args)
            return chat

        def train(ctx, args):
            self.trained_on = DatasetRevision.all_objects.get(pk=args['dataset_revision'])
            return {'run': {'run_id': 'r1'}, 'steps': 30}
        with patch.object(pipeline, 'pick_teacher', side_effect=lambda ctx, build: ('teacher', '')) if 'teacher' in chats else patch.object(
                tools, 'rows', return_value=[]), \
             patch.object(asking, 'gpu_for', return_value=None), \
             patch.object(asking, 'chat_with', side_effect=lambda ctx, model, **options: answer(model)), \
             patch.object(train_step, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'start_fine_tune', side_effect=train), \
             patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}), \
             patch.object(tools, 'deploy_model', return_value={}) as self.deploy:
            for _ in range(20):
                build = ModelBuild.all_objects.get(build_id=build_id)
                if build.status in ('completed', 'failed') or (until == 'waiting' and build.status == 'waiting' and pipeline.work_step(build) is None):
                    break
                pipeline.advance(build.pk)
        self.assertEqual(build.status, until, build.error)
        return build

    def truth(self, items=None):
        return dict(items or self.items)

    def models(self, **more):
        known = self.truth()
        return {'trained': lambda messages, *args: known.get(messages[-1]['content'], 'unknown'), 'base': lambda *args: 'not sure', **more}

    def trained_rows(self):
        from modelanvil.data.prepared import prepared_manifest
        return prepared_manifest(self.trained_on)['rows']

    def test_from_a_csv_to_a_scorecard_without_a_teacher(self):
        revision = self.upload()
        drafted = self.post('model-specs/draft', {'description': 'Sort support tickets for our team', 'dataset_revision': revision['revision_id']})
        self.assertEqual((drafted['spec']['task'], sorted(drafted['spec']['labels'])), ('classification', sorted(LABELS)))
        self.assertEqual({item['label']: item['count'] for item in drafted['examples']['labels']}, {'billing': 67, 'bugs': 67, 'other': 66})
        self.assertEqual((drafted['examples']['split']['test'], drafted['examples']['split']['train'], drafted['examples']['split']['teacher']), (30, 170, 0))
        self.assertEqual([step['id'] for step in drafted['plan']['steps']][:3], ['test', 'approve', 'write'])
        self.assertIn('30 of your 200 rows', drafted['plan']['steps'][0]['detail'])
        self.assertIsNone(drafted['plan']['teacher'])
        build = self.run_build(self.start(revision['id'], deploy='if_better')['build_id'], self.models())
        self.assertNotIn('teacher', {model for model, _ in self.asked})
        tested = {case['input'] for case in build.test_cases}
        rows = self.trained_rows()
        learned = {item['blocks'][0]['text'] for item in rows}
        self.assertEqual((len(tested), len(learned)), (30, 170))
        self.assertFalse(tested & learned, 'a held-out row reached training')
        self.assertEqual(Counter(item['metadata']['row_source']['by'] for item in rows), {'uploaded': 170})
        self.assertEqual(self.trained_on.metadata['row_sources']['teachers'], [])
        detail = self.client.get(f'/api/v1/model-builds/{build.build_id}/').json()
        self.assertEqual((detail['verdict'], detail['evaluation']['test_author'], detail['evaluation']['cases']), ('better', 'person', 30))
        self.assertEqual({key: detail['split'][key] for key in ('file_rows', 'train', 'test', 'teacher', 'dropped')},
                         {'file_rows': 200, 'train': 170, 'test': 30, 'teacher': 0, 'dropped': {}})
        self.assertNotIn('split_rows', detail['result'])
        self.assertEqual([step['state'] for step in detail['steps']][:3], ['done', 'skipped', 'skipped'])
        self.assertTrue(LineageEdge.all_objects.filter(relation='build_training_rows').exists())
        self.deploy.assert_called_once()

    def test_rows_keep_who_wrote_them_through_a_fix_and_a_build(self):
        """A dataset an earlier teacher wrote is not passed off as the person's own when a second build trains on it."""
        lines = [{'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': label}], **({'written_by': 'teacher'} if n < 100 else {})}
                 for n, (text, label) in enumerate(self.items)]
        with row_sources.declared({'id': 'far/x', 'name': 'Far Model', 'terms': {'license': 'MIT'}}):
            revision = self.upload(''.join(json.dumps(line) + '\n' for line in lines), 'jsonl')
        fixed = self.post('model-builds/examples/edit', {'dataset_revision': revision['revision_id'], 'merge': {'labels': ['bugs'], 'into': 'other'}}, 201)
        made = DatasetRevision.all_objects.get(revision_id=fixed['source']['revision_id']).metadata['row_sources']
        self.assertEqual((made['rows']['corrected'], made['rows']['teacher'], made['rows']['uploaded']), (67, 67, 66))
        self.items = [(text, 'other' if label == 'bugs' else label) for text, label in self.items]
        self.run_build(self.start(fixed['source']['revision_id'])['build_id'], self.models())
        found = self.trained_on.metadata['row_sources']
        self.assertEqual(sum(found['rows'].values()), self.trained_on.row_count)
        self.assertTrue(all(found['rows'][kind] for kind in ('corrected', 'teacher', 'uploaded')), found)
        self.assertEqual([(t['name'], t['terms'], t['rows'], t['corrected'] > 0) for t in found['teachers']], [('Far Model', {'license': 'MIT'}, found['rows']['teacher'], True)])
        # A version from before this was recorded says so, instead of calling its rows uploaded.
        DatasetRevision.all_objects.filter(revision_id=fixed['source']['revision_id']).update(metadata={})
        self.assertEqual(own_data.training_records([{'input': 'a', 'answer': 'b', 'group': 'g', 'mark': None}], [], False).count('not_recorded'), 1)

    def test_a_build_that_stopped_while_its_dataset_was_prepared_can_carry_on(self):
        build_id = self.start(self.upload()['id'])['build_id']
        real = tools.Context.ok

        def fails(ctx, method, path, *args, **options):
            if path.endswith('/prepare/'):
                raise tools.ToolError('Preparing the dataset failed.')
            return real(ctx, method, path, *args, **options)
        with patch.object(tools.Context, 'ok', fails):
            self.assertEqual(self.run_build(build_id, self.models(), until='failed').step, 'train')
        self.post(f'model-builds/{build_id}/resume', {})
        self.run_build(build_id, self.models())
        self.assertRegex(self.trained_on.dataset.name, r'\(training rows, build \w{8}-\w{8}\) 2$')

    def test_no_chat_model_is_needed_when_labels_are_full(self):
        """``pick_teacher`` is the real one and no chat model exists, so asking for a teacher would fail the build."""
        with patch.object(pipeline, 'pick_teacher', side_effect=AssertionError('a teacher was asked for')):
            build = self.start(self.upload()['id'])
        self.assertEqual((build['teacher_choice']['where'], build['plan']['teacher']), ('nobody', None))
        self.run_build(build['build_id'], self.models())

    def test_rows_that_turn_out_too_few_stop_the_build_when_nobody_was_chosen(self):
        saved = ModelBuild.all_objects.get(build_id=self.start(self.upload()['id'])['build_id'])
        saved.result = {'split': {'fill': {'bugs': 2}}}
        with self.assertRaisesMessage(progress.StepError, 'too few rows to train on (bugs: 2 more). Nothing was sent to a teacher model'):
            pipeline.pick_teacher(None, saved)

    def test_the_teacher_fills_only_short_labels_and_sees_no_row(self):
        self.items = [(message(n), LABELS[n % 2]) for n in range(200)] + [(message(300 + n), 'other') for n in range(4)]
        written = re.compile(r'^\[([^\]]+)\]')
        known = self.truth()
        models = self.models(teacher=fake_chat())
        models['trained'] = lambda messages, *args: known.get(messages[-1]['content']) or written.sub(r'\1', messages[-1]['content'])
        started = self.start(self.upload()['id'], teacher_model='this_computer')
        self.assertIn('never your rows', next(step for step in started['plan']['steps'] if step['id'] == 'write')['detail'])
        build = self.run_build(started['build_id'], models)
        split = build.result['split']
        rows = self.trained_rows()
        by_author = Counter(item['metadata']['row_source']['by'] for item in rows)
        self.assertEqual((by_author['uploaded'], by_author['teacher']), (split['train'], split['teacher']))
        self.assertGreater(split['teacher'], 0)
        self.assertEqual({item['blocks'][1]['text'] for item in rows if item['metadata']['row_source']['by'] == 'teacher'}, {'other'})
        self.assertEqual([teacher['rows'] for teacher in self.trained_on.metadata['row_sources']['teachers']], [split['teacher']])
        self.assertEqual({case['author'] for case in build.test_cases}, {'person'})
        self.assertTrue({case['input'] for case in build.test_cases} <= set(known))
        self.assertEqual(split['train'] + split['test'] + sum(split['dropped'].values()) + split['teacher'], len(self.items) + split['teacher'])
        teacher_saw = ' '.join(text for model, text in self.asked if model == 'teacher')
        self.assertTrue(teacher_saw)
        for text in known:
            self.assertNotIn(text, teacher_saw)

    def test_a_person_checks_the_test_and_training_leaves_out_what_they_add(self):
        build = self.run_build(self.start(self.upload()['id'], review='me')['build_id'], self.models(), until='waiting')
        self.assertEqual({step['id']: step['state'] for step in build.steps if step['id'] in ('test', 'approve', 'write')},
                         {'test': 'done', 'approve': 'waiting', 'write': 'skipped'})
        kept = next(text for text, answer in self.items if text not in {case['input'] for case in build.test_cases})
        self.post(f'model-builds/{build.build_id}/test-cases', {'input': kept.upper(), 'expected': self.truth()[kept]}, 201)
        self.post(f'model-builds/{build.build_id}/approve', {})
        build = self.run_build(build.build_id, self.models())
        learned = {item['blocks'][0]['text'] for item in self.trained_rows()}
        self.assertNotIn(kept, learned)
        split = build.result['split']
        self.assertEqual((split['train'], split['test'], split['dropped'], len(learned)), (169, 30, {'repeats_test': 1}, 169))
        self.assertEqual(build.test_version.cases_count, 31)

    def test_rows_an_earlier_test_of_the_model_asked_are_not_trained_on(self):
        first = self.run_build(self.start(self.upload()['id'], review='me')['build_id'], self.models(), until='waiting')
        self.post(f'model-builds/{first.build_id}/approve', {})
        first = self.run_build(first.build_id, self.models())
        asked = {case['input'] for case in first.test_cases}
        self.items += [(message(400 + n), LABELS[n % 3]) for n in range(100)]
        second = self.run_build(self.start(self.upload(name='more')['id'])['build_id'], self.models())
        self.assertEqual(second.name, first.name)
        self.assertFalse(asked & {item['blocks'][0]['text'] for item in self.trained_rows()})
        split = second.result['split']
        self.assertEqual(split['train'] + split['test'] + sum(split['dropped'].values()), 300)

    def approved_test(self):
        """An approved test made of 30 of the 200 rows, and the build that has it."""
        first = self.run_build(self.start(self.upload()['id'], review='me')['build_id'], self.models(), until='waiting')
        self.post(f'model-builds/{first.build_id}/approve', {})
        first.refresh_from_db()
        return first

    def test_new_rows_are_scored_on_the_same_test(self):
        first = self.approved_test()
        test, asked = {'test_version': str(first.test_version.suite_version_id)}, {case['input'] for case in first.test_cases}
        self.items += [(message(400 + n), LABELS[n % 3]) for n in range(100)] + [(next(iter(asked)).upper() + '!', self.truth()[next(iter(asked))])]
        revision = self.upload(name='more')
        for name in (first.name, 'another-name'):
            with self.subTest(name=name):
                spec = {**first.spec, 'name': name}
                drafted = self.post('model-specs/draft', {'spec': spec, 'dataset_revision': revision['id'], **test})
                split = drafted['examples']['split']
                self.assertEqual((split['train'], split['test'], split['teacher'], split['dropped']), (270, 0, 0, {'copy': 1, 'repeats_test': 30}))
                self.assertIn('30 of your rows match its cases', drafted['plan']['steps'][0]['detail'])
                self.assertNotIn('small_test', [check['code'] for check in drafted['examples']['checks']])
                started = self.post('model-builds', {'spec': spec, 'dataset_revision': revision['id'], 'review': 'skip', **test}, 201)
                build = self.run_build(started['build_id'], self.models())
                self.assertEqual({case['input'] for case in build.test_cases}, asked)
                self.assertEqual(build.test_version, first.test_version)
                self.assertEqual({step['id']: step['state'] for step in build.steps if step['id'] in ('test', 'approve')}, {'test': 'done', 'approve': 'skipped'})
                self.assertEqual(build.steps[0]['title'], 'Use an approved blind test')
                self.assertIn('Uses version 1 of', build.steps[0]['note'])
                learned = {teacher_words(item['blocks'][0]['text']) for item in self.trained_rows()}
                self.assertEqual(len(learned), 270)
                self.assertFalse({teacher_words(text) for text in asked} & learned)
                split = build.result['split']
                self.assertEqual(split['train'] + split['test'] + sum(split['dropped'].values()), 301)
                self.assertEqual(build.result['evaluation']['cases'], 30)

    def test_changing_the_reused_test_makes_a_version_and_keeps_the_counts_right(self):
        first = self.approved_test()
        started = self.start(self.upload(name='again')['id'], review='me', test_version=str(first.test_version.suite_version_id))
        build = self.run_build(started['build_id'], self.models(), until='waiting')
        kept = next(text for text, _ in self.items if text not in {case['input'] for case in build.test_cases})
        self.post(f'model-builds/{build.build_id}/test-cases', {'input': kept, 'expected': self.truth()[kept]}, 201)
        self.post(f'model-builds/{build.build_id}/approve', {})
        build = self.run_build(build.build_id, self.models())
        self.assertEqual((build.test_version.suite, build.test_version.revision_no), (first.test_version.suite, 2))
        split = build.result['split']
        self.assertEqual((split['train'], split['dropped']), (169, {'repeats_test': 31}))

    def test_a_file_that_only_repeats_the_test_cannot_start(self):
        first = self.approved_test()
        truth = self.truth()
        self.items = [(case['input'], truth[case['input']]) for case in first.test_cases]
        refused = self.post('model-builds', {'spec': first.spec, 'dataset_revision': self.upload(name='same')['id'],
                                             'test_version': str(first.test_version.suite_version_id)}, 400)
        self.assertIn('Only 0 rows can be used', str(refused))

    def test_rows_of_a_tested_group_and_reserved_rows_stay_out(self):
        items = [{**r, 'group': f'g{r["row"] // 2}', 'reserved': r['row'] == 21} for r in rows(40)]
        train, repeats, unused = own_data.beside_test(items, [message(10)])
        self.assertEqual(([r['row'] for r in repeats], [r['row'] for r in unused], len(train)), ([10, 11], [20, 21], 36))

    def test_a_case_added_later_keeps_the_whole_group_of_its_row_out_of_training(self):
        items = [{**r, 'group': f'g{r["row"] // 2}'} for r in rows(40)]
        build = ModelBuild(result={'split_rows': {'train': [row['id'] for row in items]}})
        with patch.object(source_rows, 'examined', return_value={'rows': items}), patch.object(fixed_tests, 'kept_apart', return_value=[message(10)]):
            train, repeated = source_rows.for_training(build)
        self.assertEqual(([row['row'] for row in repeated], len(train)), ([10, 11], 38))

    def test_short_labels_without_a_chat_model_stop_early_with_a_way_on(self):
        self.items = [(message(n), LABELS[n % 2]) for n in range(100)] + [(message(300), 'other')]
        build = self.run_build(self.start(self.upload()['id'], teacher_model='this_computer')['build_id'], self.models(), until='failed')
        self.assertEqual(build.step, 'write')
        self.assertIn('other: 7 more', build.error)

    def test_the_check_before_the_start_asks_for_a_teacher_only_when_rows_are_missing(self):
        body = {'description': 'Sort support tickets for our team', 'review': 'skip'}
        room = patch.object(needs, '_free', return_value=(1, 100 * needs.GB))
        with patch.object(pipeline, 'check_start', self.check_start), room:
            started = self.post('model-builds', {**body, 'dataset_revision': self.upload()['id']}, 201)
            build = self.run_build(started['build_id'], self.models())
            self.assertFalse(pipeline.needs_teacher(build))
            self.items = [(message(n), LABELS[n % 2]) for n in range(100)] + [(message(300), 'other')]
            short = {**body, 'dataset_revision': self.upload(name='short')['id']}
            self.assertIn('Choose who writes the examples', json.dumps(self.post('model-builds', short, 400)))
            refused = self.post('model-builds', {**short, 'teacher_model': 'this_computer'}, 400)
        self.assertIn('there is no chat model here', json.dumps(refused))

    def test_every_format_and_a_saved_version_start_a_build(self):
        objects = [{'prompt': text, 'response': answer} for text, answer in self.items]
        for fmt, content in (('csv', None), ('json', json.dumps(objects)), ('jsonl', '\n'.join(map(json.dumps, objects)))):
            with self.subTest(fmt=fmt):
                revision = self.upload(content, fmt, name=fmt)
                started = self.start(revision['revision_id'], review='me')
                self.assertEqual(started['split'], None)
                self.assertEqual((started['source']['revision_id'], started['source']['revision_no'], started['source']['dataset_name']), (revision['revision_id'], 1, fmt))
                self.assertEqual(started['source']['mapping'], {'mode': 'prompt_response', 'prompt_field': 'ticket', 'response_field': 'team'} if fmt == 'csv' else {'mode': 'auto'})
                self.post(f'model-builds/{started["build_id"]}/cancel', {})

    def test_a_build_from_another_workspace_just_before_does_not_get_in_the_way(self):
        """One runner carries every workspace's builds, so the last one's workspace must not decide what this build may read."""
        started = self.start(self.upload()['id'])
        set_active_tenant(uuid.uuid4())
        set_active_project(uuid.uuid4())
        self.run_build(started['build_id'], self.models())

    def test_a_later_version_does_not_change_the_build(self):
        revision = self.upload()
        started = self.start(revision['id'])
        made = self.post('model-builds/examples/edit', {'dataset_revision': revision['revision_id'], 'exclude': list(range(1, 101))}, 201)
        self.assertEqual(made['source']['revision_no'], 2)
        build = self.run_build(started['build_id'], self.models())
        self.assertEqual((build.source['revision_id'], build.source_revision_id, build.result['split']['file_rows']), (revision['revision_id'], revision['id'], 200))

    def test_a_version_that_is_gone_stops_the_build(self):
        started = self.start(self.upload()['id'])
        ModelBuild.all_objects.filter(build_id=started['build_id']).update(source_revision=None)
        self.assertIn('no longer available', self.run_build(started['build_id'], self.models(), until='failed').error)

    def test_another_projects_version_is_not_found(self):
        revision = self.upload()
        other = self.client_for(self.new_project('other'))
        for path, body in (('model-builds', {'description': 'Sort support tickets for us'}), ('model-specs/draft', {'description': 'Sort support tickets for us'}),
                           ('model-builds/examples/report', {'spec': spec_for()}), ('model-builds/examples/edit', {'exclude': [1]})):
            for value in (revision['revision_id'], revision['id'], 'nonsense'):
                self.assertEqual(other.post(f'/api/v1/{path}/', {**body, 'dataset_revision': value}, format='json').status_code, 404, path)
        viewer = self.client_for(self.project, Role.VIEWER)
        self.assertEqual(viewer.post('/api/v1/model-builds/', {'description': 'Sort support tickets for us', 'dataset_revision': revision['id']}, format='json').status_code, 403)
        self.assertFalse(ModelBuild.all_objects.exists())

    def test_unusable_examples_are_refused_before_a_build_exists(self):
        text = self.upload('\n'.join(json.dumps({'text': message(n)}) for n in range(20)), 'jsonl', name='plain')
        refused = self.post('model-builds', {'description': 'Sort support tickets for us', 'dataset_revision': text['id']}, 400)
        self.assertIn('no answers to learn from', json.dumps(refused))
        self.items = [(message(n), f'team {chr(97 + n % 14)}') for n in range(140)]
        many = self.upload(name='many')
        refused = self.post('model-builds', {'spec': spec_for(), 'dataset_revision': many['id']}, 400)
        self.assertIn('14 labels', json.dumps(refused))
        with self.assertRaises(tools.ToolError):
            self.upload('Ticket,Team\n"unclosed', name='broken')
        self.assertFalse(ModelBuild.all_objects.exists())

    def test_different_labels_must_be_settled_first(self):
        revision = self.upload()
        body = {'spec': spec_for(('billing', 'bugs', 'refunds')), 'dataset_revision': revision['id'], 'review': 'skip', 'teacher_model': 'this_computer'}
        self.assertIn('other (66)', json.dumps(self.post('model-builds', body, 400)))
        planned = self.post('model-specs/draft', {'spec': body['spec'], 'dataset_revision': revision['id']})
        self.assertEqual(planned['examples']['difference']['only_in_description'], ['refunds'])
        started = self.post('model-builds', {**body, 'accept_differences': model_spec.difference_keys(planned['plan'])}, 201)
        self.assertEqual(started['spec']['labels'], ['billing', 'bugs', 'refunds'])
        self.post('model-builds', {**body, 'spec': spec_for()}, 201)

    def test_fixes_make_a_new_version_and_the_report_follows(self):
        self.items += [(message(901), 'Billing'), (message(902), 'Billing'), (message(903), 'bugs'), (message(903), 'other')]
        first = self.upload()
        def report(revision, labels=LABELS):
            return self.post('model-builds/examples/report', {'dataset_revision': revision, 'spec': spec_for(labels)})
        before = report(first['revision_id'], (*LABELS, 'Billing'))
        merge = next(item for item in before['checks'] if item['code'] == 'similar_labels')['action']
        merged = self.post('model-builds/examples/edit', {'dataset_revision': first['revision_id'], 'merge': {'labels': merge['labels'], 'into': merge['into']}}, 201)
        self.assertEqual((merged['changed'], merged['previous']), (2, first['revision_id']))
        after = report(merged['source']['revision_id'])
        self.assertEqual({item['label']: item['count'] for item in after['labels']}['billing'], 69)
        clash = next(item for item in after['checks'] if item['code'] == 'contradiction')['action']['rows']
        self.assertEqual(clash, [203, 204])
        fixed = self.post('model-builds/examples/edit', {'dataset_revision': merged['source']['revision_id'], 'exclude': clash}, 201)
        clean = report(fixed['source']['revision_id'])
        self.assertEqual((clean['checks'], clean['split']['file_rows'], clean['split']['dropped']), ([], 204, {'removed_before': 2}))
        self.assertEqual(report(first['revision_id'], (*LABELS, 'Billing')), before)  # going back undoes both
        for bad in ({'exclude': []}, {'exclude': [9999]}, {'exclude': list(range(1, 205))}, {'merge': {'labels': ['nope'], 'into': 'x'}}, {'merge': 'x'}):
            self.post('model-builds/examples/edit', {'dataset_revision': first['revision_id'], **bad}, 400)

    def test_private_details_are_counted_and_no_row_is_logged(self):
        self.items += [('reach me at sam@example.com or 212-555-0188', 'bugs')]
        written = []
        with patch.object(logging.Logger, 'handle', lambda logger, record: written.append(f'{record.getMessage()} {record.__dict__}')):
            logging.getLogger('modelanvil').error('a line that is always written')
            revision = self.upload()
            seen = self.post('model-builds/examples/report', {'dataset_revision': revision['id'], 'spec': spec_for()})
            self.run_build(self.start(revision['id'])['build_id'], self.models())
        self.assertEqual(seen['private_details'], {'count': 1, 'kinds': {'email': 1, 'phone': 1}})
        self.assertEqual((seen['sends_rows'], [item['severity'] for item in seen['checks']]), (False, ['note']))
        logged = '\n'.join(written)
        self.assertIn('always written', logged)
        self.assertNotIn('sam@example.com', logged)
        self.assertNotIn(message(5), logged)

    def test_an_agent_builds_from_a_file_in_two_calls(self):
        revision = self.upload()
        started = tools.start_model_build(self.context(), {'description': 'Sort support tickets for our team', 'dataset_revision': revision['id']})
        self.assertEqual((started['status'], started['source']['dataset_name']), ('queued', 'tickets'))
        with self.assertRaises(tools.ToolError):
            tools.start_model_build(self.context(), {'dataset_revision': revision['id']})
