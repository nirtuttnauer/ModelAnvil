"""The blind test belongs to the person: correcting, removing and adding cases before approval."""
from django.test import TestCase, override_settings

from modelanvil.builds import tests as flow
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Role, User, generate_api_key


def example(message, target='billing', split='train'):
    return {'input': message, 'answer': target, 'target': target, 'status': 'verified', 'split': split}


@override_settings(ALLOWED_HOSTS=['testserver'])
class BlindTestCase(TestCase):
    """A workspace with an engineer, as in the build flow tests, and a build that waits for its blind test."""
    setUp = flow.BuildFlowTests.setUp
    start = flow.BuildFlowTests.start
    run_until = flow.BuildFlowTests.run_until

    def waiting(self, cases=3, ids=True):
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        build.status, build.step = 'waiting', 'approve'
        build.examples = [example('I was charged twice for my October invoice, please refund one payment')]
        build.test_cases = [{**({'id': f'c{n}'} if ids else {}), 'input': f'question {n} about topic{n}', 'expected': 'bugs', 'target': 'bugs', 'author': 'teacher'}
                            for n in range(1, cases + 1)]
        build.save()
        self.url = f'/api/v1/model-builds/{build.build_id}/'
        return build

    def patch_case(self, case, body, code=200):
        response = self.client.patch(f'{self.url}test-cases/{case}/', body, format='json')
        self.assertEqual(response.status_code, code, response.content)
        return response

    def add_case(self, message, expected='billing', code=201):
        response = self.client.post(f'{self.url}test-cases/', {'input': message, 'expected': expected}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        return response

    def cases(self):
        reset_context()
        return self.client.get(self.url).json()['test_cases']


class ChangeCasesTests(BlindTestCase):
    def test_an_old_build_reads_with_the_same_ids_every_time(self):
        build = self.waiting(ids=False)
        first, second = self.cases(), self.cases()
        self.assertEqual([case['id'] for case in first], ['c1', 'c2', 'c3'])
        self.assertEqual(first, second)
        self.patch_case('c2', {'expected': 'other'})  # a change saves the IDs it was made with
        build.refresh_from_db()
        self.assertEqual([case['id'] for case in build.test_cases], ['c1', 'c2', 'c3'])
        build.result = {'cases': [{'input': 'a'}, {'input': 'b'}]}
        build.save()
        self.assertEqual([case['id'] for case in self.client.get(self.url).json()['result']['cases']], ['c1', 'c2'])

    def test_a_correction_is_saved_with_the_original_and_who_made_it(self):
        self.waiting()
        self.patch_case('c1', {'expected': 'OTHER', 'input': 'My own wording of the message'})
        case = self.cases()[0]  # a new read from the database, as after a reload or a restart
        self.assertEqual((case['input'], case['expected'], case['target'], case['author']), ('My own wording of the message', 'other', 'other', 'person'))
        self.assertEqual(case['original'], {'input': 'question 1 about topic1', 'expected': 'bugs', 'target': 'bugs', 'author': 'teacher'})
        self.assertEqual((case['changed']['by'], case['checked']['by']), ('engineer', 'engineer'))
        self.patch_case('c1', {'expected': 'billing'})
        self.assertEqual(self.cases()[0]['original']['expected'], 'bugs')  # still the first text, not the last one
        self.patch_case('c1', {'expected': 'bugs', 'input': 'question 1 about topic1'})
        case = self.cases()[0]
        self.assertEqual((case['author'], 'original' in case, 'changed' in case), ('teacher', False, False))

    def test_cases_can_be_checked_removed_put_back_and_added(self):
        self.waiting()
        self.patch_case('c1', {'checked': True})
        self.assertIn('checked', self.cases()[0])
        self.patch_case('c1', {'checked': False})
        self.assertNotIn('checked', self.cases()[0])
        removed = self.client.delete(f'{self.url}test-cases/c2/').json()
        self.assertEqual(([c['id'] for c in removed['test_cases']], [c['id'] for c in removed['removed_cases']]), (['c1', 'c3'], ['c2']))
        self.assertEqual(self.client.delete(f'{self.url}test-cases/c2/').status_code, 400)
        self.client.delete(f'{self.url}test-cases/c3/')
        self.add_case('Where can I see last month\'s bill?')
        self.patch_case('c2', {'removed': False})
        self.patch_case('c2', {'removed': False}, code=400)
        self.assertEqual([(c['id'], c['author']) for c in self.cases()], [('c1', 'teacher'), ('c2', 'teacher'), ('c4', 'person')])

    def test_a_copy_of_an_example_written_while_the_test_waits_is_refused(self):
        build = self.waiting()
        written = {key: value for key, value in build.examples[0].items() if key != 'split'}  # splits come when writing ends
        build.examples = [written, {**written, 'input': 'My parcel arrived with a broken lid', 'status': 'rejected'}]
        build.save()
        self.assertIn('copies a training example', self.add_case(written['input'], code=400).content.decode())
        self.add_case('My parcel arrived with a broken lid')  # a dropped example never trains

    def test_copies_of_training_examples_are_refused_with_that_reason(self):
        self.waiting()
        exact = 'I was charged twice for my October invoice, please refund one payment'
        reworded = 'Please refund one payment: I was charged twice for the October invoice'
        for message in (exact, exact.upper() + '!', reworded):
            with self.subTest(message=message):
                for refused in (self.add_case(message, code=400), self.patch_case('c1', {'input': message}, code=400)):
                    self.assertIn('copies a training example', refused.content.decode())
        self.assertIn('already in the test, as case 2', self.add_case('Question 2 about topic2?', code=400).content.decode())
        self.add_case('My card expired, how do I pay now?')
        self.assertEqual(len(self.cases()), 4)

    def test_labels_outside_the_spec_and_unusable_requests_are_refused(self):
        self.waiting()
        refused = [self.patch_case('c1', {'expected': 'sales'}, code=400), self.add_case('Something new here', 'sales', code=400)]
        for response in refused:
            self.assertIn('billing, bugs, other', response.content.decode())
        for body in ({}, {'input': ' '}, {'expected': None}, {'checked': 'yes'}, {'removed': True}, {'author': 'teacher'}, {'input': 'x' * 2001}):
            self.patch_case('c1', body, code=400)
        self.patch_case('c9', {'checked': True}, code=400)
        self.assertEqual(self.cases()[0]['input'], 'question 1 about topic1')

    def test_extraction_answers_must_be_json_objects(self):
        build = self.waiting()
        build.spec = {**build.spec, 'task': 'extraction', 'metric': 'json_match'}
        build.save()
        self.assertIn('JSON object', self.add_case('Order 12 came on Friday', 'order 12', code=400).content.decode())
        self.add_case('Order 12 came on Friday', '{"order": "12"}')

    def test_nothing_changes_after_approval(self):
        build = self.waiting()
        self.assertEqual(self.client.post(f'{self.url}approve/').status_code, 200)
        self.patch_case('c1', {'expected': 'other'}, code=400)
        self.add_case('My card expired, how do I pay now?', code=400)
        self.assertEqual(self.client.delete(f'{self.url}test-cases/c1/').status_code, 400)
        before = build.test_cases
        build.refresh_from_db()
        self.assertEqual(build.test_cases, before)

    def test_an_empty_test_cannot_be_approved(self):
        self.waiting(cases=1)
        self.client.delete(f'{self.url}test-cases/c1/')
        self.assertIn('empty', self.client.post(f'{self.url}approve/').content.decode())


class ReviewerTests(BlindTestCase):
    """A reviewer owns the test with the team, but not the build around it."""

    def sign_in(self, role, name):
        user = User.objects.create(email=f'{role}@example.invalid', name=name)
        Membership.objects.create(tenant=self.tenant, user=user, role=role)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=role, role=role, created_by=user, secret_hash=hashed)
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))

    def test_a_reviewer_corrects_and_approves_and_is_named(self):
        build = self.waiting()
        self.sign_in(Role.REVIEWER, 'Rina Levi')
        self.patch_case('c1', {'expected': 'billing'})
        self.add_case('My card expired, how do I pay now?')
        self.assertEqual(self.client.delete(f'{self.url}test-cases/c2/').status_code, 200)
        for path in ('cancel', 'resume', 'deploy'):
            self.assertEqual(self.client.post(f'{self.url}{path}/', {}, format='json').status_code, 403, path)
        self.assertEqual(self.client.post('/api/v1/model-builds/', {'spec': self.spec}, format='json').status_code, 403)
        approved = self.client.post(f'{self.url}approve/')
        self.assertEqual(approved.status_code, 200, approved.content)
        self.assertEqual(approved.json()['approved_by'], {'name': 'Rina Levi', 'agent': ''})
        listed = self.client.get('/api/v1/model-builds/').json()['results'][0]
        self.assertEqual((listed['approved_by']['name'], bool(listed['approved_at'])), ('Rina Levi', True))
        build.refresh_from_db()
        self.assertEqual((build.status, build.test_cases[0]['changed']['by']), ('running', 'Rina Levi'))

    def test_a_viewer_reads_the_test_and_changes_nothing(self):
        build = self.waiting()
        self.sign_in(Role.VIEWER, 'Vera')
        self.assertEqual(len(self.cases()), 3)
        self.patch_case('c1', {'expected': 'billing'}, code=403)
        self.add_case('My card expired, how do I pay now?', code=403)
        self.assertEqual(self.client.delete(f'{self.url}test-cases/c1/').status_code, 403)
        self.assertEqual(self.client.post(f'{self.url}approve/').status_code, 403)
        before = build.test_cases
        build.refresh_from_db()
        self.assertEqual((build.status, build.test_cases, build.approved_by), ('waiting', before, {}))
