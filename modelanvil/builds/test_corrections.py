"""Correcting a build's model in the Inbox: pick one of its labels, and never train on what its blind test asks."""
import hashlib
import json
from pathlib import Path

from django.db import connection
from django.test import SimpleTestCase
from django.test.utils import CaptureQueriesContext

from modelanvil.builds import corrections, fixed_tests
from modelanvil.builds import tests as flow
from modelanvil.builds.test_blind_test import BlindTestCase
from modelanvil.core.tenancy import reset_context
from modelanvil.runners.models import ChatExample, ModelDeployment, ModelVersion

PATH = '/api/v1/failures/'


class CorrectionTests(BlindTestCase):
    held_back = flow.BuildFlowTests.held_back

    def setUp(self):
        super().setUp()
        self.build, self.version = self.held_back()
        self.build.test_cases = [{'id': f'c{n}', 'input': f'question {n} about topic{n}', 'expected': 'bugs', 'target': 'bugs', 'author': 'teacher'} for n in range(1, 4)]
        self.build.output_version = self.version
        fixed_tests.freeze(self.build)
        self.build.save()
        self.deployment = ModelDeployment.all_objects.create(tenant_id=self.build.tenant_id, project=self.build.project, name='sorter', model_version=self.version)

    def report(self, message='My card was charged twice', reply='bugs', **extra):
        response = self.client.post(PATH, {'deployment': 'sorter', 'messages': [{'role': 'user', 'content': message}], 'reply': reply, **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        return response.json()

    def fix(self, row, reply, code=200):
        response = self.client.post(f'{PATH}{row["failure_id"]}/train/', {'reply': reply}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.content.decode()

    def test_a_mistake_is_corrected_by_picking_a_label(self):
        row = self.report()
        self.assertEqual(row['answers'], {'labels': self.build.spec['labels'], 'given': 'bugs'})
        listed = self.client.get(PATH).json()['results'][0]
        self.assertEqual(listed['answers'], row['answers'])
        self.assertIn("is not one of this model's labels. Pick one of: billing, bugs, other", self.fix(row, 'It should be billing', 400))
        self.assertIn('already answered bugs', self.fix(row, 'BUGS', 400))
        self.assertIn('"status":"trained"', self.fix(row, 'Billing'))
        self.assertEqual(ChatExample.all_objects.get().messages[-1], {'role': 'assistant', 'content': 'billing'})

    def test_a_reply_that_is_no_label_offers_every_label(self):
        self.assertEqual(self.report(reply='refunds')['answers'], {'labels': self.build.spec['labels'], 'given': None})
        # A label the replaced version knew and the live one does not: today's labels are offered.
        earlier = ModelVersion.all_objects.create(tenant_id=self.build.tenant_id, model=self.version.model, revision_no=3, tokenizer=self.version.tokenizer, architecture_ref='llama')
        row = self.report(message='Where is my parcel', reply='delivery')
        from modelanvil.runners.models import FailureReport
        FailureReport.all_objects.filter(failure_id=row['failure_id']).update(model_version=earlier)
        again = self.client.get(f'{PATH}{row["failure_id"]}/').json()
        self.assertEqual(again['answers'], {'labels': self.build.spec['labels'], 'given': None})

    def test_models_that_write_replies_keep_free_text(self):
        self.build.spec = {**self.build.spec, 'task': 'chat', 'labels': []}
        self.build.save()
        row = self.report(reply='We never close.')
        self.assertIsNone(row['answers'])
        self.fix(row, 'We are open from 9 to 5.')
        self.deployment.model_version = ModelVersion.all_objects.create(tenant_id=self.build.tenant_id, model=self.version.model, revision_no=3,
                                                                        tokenizer=self.version.tokenizer, architecture_ref='llama')
        self.deployment.save()
        self.assertIsNone(self.report(message='And on Sundays?', reply='Yes')['answers'])  # a model no build made

    def test_a_blind_case_and_its_near_copies_never_become_training(self):
        exact = self.fix(self.report('Question 2, about topic2!', 'other'), 'billing', 400)
        self.assertIn('case 2 of', exact)
        self.assertIn('version 1', exact)
        self.assertIn('correct the case before you approve it', exact)
        near = self.fix(self.report('question 3 about topic3 please', 'other'), 'billing', 400)
        self.assertIn('nearly the same as case 3 of', near)
        self.assertIn('choose Add a case before you approve it. That makes the next version of the test.', near)
        self.assertFalse(ChatExample.all_objects.exists())
        self.fix(self.report('The export button is broken', 'other'), 'bugs')

    def test_the_test_of_an_older_build_counts_too(self):
        self.build.test_version = None
        self.build.save()
        self.assertEqual(corrections.repeats_test(self.build, ['question 1 about topic1'])['case'], '1')

    def test_a_long_inbox_asks_the_database_no_more_than_a_short_one(self):
        def queries():
            with CaptureQueriesContext(connection) as seen:
                self.assertEqual(self.client.get(PATH).status_code, 200)
            reset_context()
            return len(seen)
        self.report()
        one = queries()
        for n in range(8):
            self.report(message=f'Another message {n}')
        self.assertEqual(queries(), one)


class RebuildMessagesTests(SimpleTestCase):
    """scripts/rebuild_messages.py: the messages that show whether corrections help."""
    FOLDER = Path(__file__).resolve().parents[2] / 'docs' / 'engineering' / 'verification' / 'rebuild-messages'

    def test_the_kept_files_are_the_recorded_ones_and_do_not_overlap(self):
        from scripts import rebuild_messages
        record, sets = json.loads((self.FOLDER / 'record.json').read_text(encoding='utf-8')), rebuild_messages.read(self.FOLDER)
        for name, kept in record['sets'].items():
            self.assertEqual((len(sets[name]), hashlib.sha256((self.FOLDER / f'{name}.csv').read_bytes()).hexdigest()), (kept['messages'], kept['sha256']))
        self.assertEqual(rebuild_messages.overlaps([], sets), [])

    def test_an_overlap_is_found_with_both_places(self):
        from scripts import rebuild_messages
        sets = {'finding': [('play some jazz music now', 'music')], 'checking': [('Play some jazz music now!', 'music'), ('wake me up at six', 'alarm')]}
        self.assertEqual([(place, other) for place, _, other, _ in rebuild_messages.overlaps(['wake me at six'], sets)], [('checking', 'finding'), ('checking', 'the build')])
