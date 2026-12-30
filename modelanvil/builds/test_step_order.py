"""The blind test comes first: what a runner does before, while and after a person approves it, and builds from the old order."""
from datetime import timedelta
from unittest.mock import patch

from django.utils import timezone

from modelanvil.agent_access import tools
from modelanvil.builds import asking, blind_test, pipeline, progress, teacher
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_blind_test import BlindTestCase
from modelanvil.builds.tests import fake_chat

OLD_ORDER = ('write', 'hold_out', 'approve', 'train', 'evaluate', 'package', 'deploy')


def old_steps():
    return [{'id': step, 'title': step, 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for step in OLD_ORDER]


class StepOrderTests(BlindTestCase):
    def teacher(self, chat=None):
        for change in (patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')),
                       patch.object(asking, 'chat_with', return_value=chat or fake_chat())):
            change.start()
            self.addCleanup(change.stop)

    def training(self):
        upload = patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 20}}).start()
        patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}).start()
        self.addCleanup(patch.stopall)
        return upload

    def open_test(self, **extra):
        build = self.run_until(self.start(**extra)['build_id'], status='waiting')
        self.url = f'/api/v1/model-builds/{build.build_id}/'
        return build

    def reload(self, build):
        return ModelBuild.all_objects.get(pk=build.pk)

    def test_the_test_is_ready_before_any_training_example_is_written(self):
        self.teacher()
        build = self.open_test()
        self.assertEqual((build.step, len(build.test_cases), build.examples), ('approve', 30, []))
        self.assertEqual([s['id'] for s in build.steps][:3], ['test', 'approve', 'write'])

    def test_edits_and_approval_made_while_examples_are_written_are_kept(self):
        chat, during = fake_chat(), []

        def person_works_meanwhile(messages, max_tokens, temperature):
            build = ModelBuild.all_objects.get()
            if build.status == 'waiting' and len(build.examples) == 3 and not during:
                during.append(self.patch_case('c1', {'expected': 'other'}).status_code)
                self.assertEqual(self.client.delete(f'{self.url}test-cases/c2/').status_code, 200)
                during.append(self.client.post(f'{self.url}approve/').data['step'])
            return chat(messages, max_tokens, temperature)
        self.teacher(person_works_meanwhile)
        build = self.open_test()
        build = pipeline.advance(build.pk)
        self.assertEqual(during, [200, 'write'])
        build = self.reload(build)
        self.assertEqual((build.status, build.step, len(build.examples)), ('running', 'train', 24))
        self.assertEqual((build.test_cases[0]['expected'], len(build.test_cases), len(build.removed_cases)), ('other', 29, 1))
        self.assertEqual(build.approved_by['name'], 'engineer')
        self.assertEqual([s['state'] for s in build.steps][:4], ['done', 'done', 'done', 'pending'])

    def test_approving_late_trains_without_more_writing_and_without_copies_of_the_test(self):
        self.teacher()
        upload = self.training()
        build = pipeline.advance(self.open_test().pk)
        self.assertIsNone(pipeline.advance(build.pk))
        upload.assert_not_called()  # nothing trains before the approval
        # A case that repeats a training example can still get in when both are written at the same moment.
        build = self.reload(build)
        kept = next(e for e in build.examples if e['split'] == 'train')
        build.test_cases[0].update(input=kept['input'])
        build.save()
        self.assertEqual(self.client.post(f'{self.url}approve/').status_code, 200)
        with patch.object(teacher, 'write_examples', side_effect=AssertionError('no more writing')):
            build = pipeline.advance(build.pk)
        self.assertEqual(build.result['kept_out_of_training'], 1)
        self.assertNotIn(kept['input'], upload.call_args.args[1]['content'])
        self.assertEqual(len(upload.call_args.args[1]['content'].splitlines()), 23)
        self.assertIn('1 that repeated a blind test case were left out', progress.step_of(build, 'train')['note'])

    def test_training_examples_never_copy_the_test(self):
        chat, copied = fake_chat(), []

        def repeats_the_test(messages, max_tokens, temperature):
            build = ModelBuild.all_objects.get()
            if build.status == 'waiting' and 'write the one message they send' in messages[0]['content'] and len(copied) < 2:
                copied.append(build.test_cases[0]['input'])
                return copied[0]
            return chat(messages, max_tokens, temperature)
        self.teacher(repeats_the_test)
        build = pipeline.advance(self.open_test().pk)
        self.assertEqual(build.examples[0]['status'], 'repeat')
        self.assertNotIn(copied[0], [e['input'] for e in build.examples if e.get('split') == 'train'])

    def test_the_teacher_is_never_shown_a_test_case(self):
        chat, prompts, private = fake_chat(), [], 'Our client Dana Example owes invoice 5521 since March'

        def writes_the_same_thing(messages, max_tokens, temperature):
            build = ModelBuild.all_objects.get()
            if build.status == 'waiting':
                prompts.append(str(messages))
                if 'write the one message they send' in messages[0]['content'] and len(prompts) < 3:
                    return private
            return chat(messages, max_tokens, temperature)
        self.teacher(writes_the_same_thing)
        build = self.open_test()
        self.patch_case('c1', {'input': private})
        build = pipeline.advance(build.pk)
        self.assertIn('repeat', [e['status'] for e in build.examples])
        self.assertTrue(prompts)
        self.assertFalse([p for p in prompts if 'Dana' in p])

    def test_a_test_that_is_due_goes_before_a_long_writing_step(self):
        chat, started = fake_chat(), []

        def another_build_starts(messages, max_tokens, temperature):
            first = ModelBuild.all_objects.order_by('created_at').first()
            if len(first.examples) == 2 and not started:
                started.append(self.start()['build_id'])
            return chat(messages, max_tokens, temperature)
        self.teacher(another_build_starts)
        first = self.open_test()
        pipeline.run_due()
        first, second = self.reload(first), ModelBuild.all_objects.get(build_id=started[0])
        self.assertEqual((len(first.examples), first.status, second.step), (3, 'waiting', 'test'))
        pipeline.run_due()
        second.refresh_from_db()
        self.assertEqual((second.step, len(second.test_cases)), ('approve', 30))
        self.assertEqual(len(self.reload(first).examples), 24)

    def test_a_writing_failure_while_waiting_can_carry_on(self):
        self.teacher()
        build = self.open_test()
        with patch.object(teacher, 'write_examples', side_effect=teacher.TeacherError('The teacher went away.')):
            build = pipeline.advance(build.pk)
        self.assertEqual((build.status, progress.step_of(build, 'write')['state'], len(build.test_cases)), ('failed', 'failed', 30))
        self.assertEqual(self.client.post(f'{self.url}resume/', {}, format='json').status_code, 200)
        build = pipeline.advance(build.pk)
        self.assertEqual((build.status, build.step), ('waiting', 'approve'))
        self.assertEqual(len(pipeline.advance(build.pk).examples), 24)

    def test_the_test_stays_apart_when_the_runner_stops_and_starts_again(self):
        chat, stopped_in = fake_chat(), []

        def stopped_twice(messages, max_tokens, temperature):
            build = ModelBuild.all_objects.get()
            for field, written in (('test_examples', build.test_examples), ('examples', build.examples)):
                if len(written) == 5 and field not in stopped_in:
                    stopped_in.append(field)
                    raise KeyboardInterrupt
            return chat(messages, max_tokens, temperature)
        self.teacher(stopped_twice)
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        stopped_at = []
        while self.reload(build).examples == [] or not all(s['state'] == 'done' for s in self.reload(build).steps if s['id'] == 'write'):
            try:
                pipeline.advance(build.pk)
            except KeyboardInterrupt:
                before = self.reload(build)
                stopped_at.append((len(before.test_examples), len(before.test_cases), len(before.examples)))
        build = self.reload(build)
        self.assertEqual(len(stopped_at), 2)
        self.assertTrue(0 < stopped_at[0][0] < 30 and stopped_at[0][1:] == (0, 0), stopped_at)
        self.assertTrue(stopped_at[1][1] == 30 and 0 < stopped_at[1][2] < 24, stopped_at)
        self.assertEqual((build.status, len(build.test_cases), len(build.examples)), ('waiting', 30, 24))
        self.assertFalse({case['input'] for case in build.test_cases} & {e['input'] for e in build.examples if e.get('split') == 'train'})

    def test_cancelling_while_examples_are_written_ahead(self):
        self.teacher()
        build = self.open_test()
        chat = fake_chat()

        def cancel_midway(messages, max_tokens, temperature):
            if len(self.reload(build).examples) == 2:
                self.client.post(f'{self.url}cancel/', {}, format='json')
            return chat(messages, max_tokens, temperature)
        with patch.object(asking, 'chat_with', return_value=cancel_midway):
            pipeline.advance(build.pk)
        self.assertEqual(self.reload(build).status, 'cancelled')

    def test_a_build_from_the_old_order_carries_on_at_its_saved_step(self):
        self.teacher()
        for step in ('write', 'approve'):
            with self.subTest(step=step):
                build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
                build.steps, build.step = old_steps(), 'write'
                build.save()
                build = self.run_until(build.build_id, step=step)
                self.assertEqual(build.step, step)
                build = self.run_until(build.build_id, status='waiting')
                self.assertEqual((len(build.examples), len(build.test_cases)), (54, 30))
                self.assertIsNone(pipeline.advance(build.pk))  # everything was written before the approval
                approved = self.client.post(f'/api/v1/model-builds/{build.build_id}/approve/')
                self.assertEqual((approved.data['step'], [s['id'] for s in approved.data['steps']]), ('train', list(OLD_ORDER)))
                self.client.post(f'/api/v1/model-builds/{build.build_id}/cancel/', {}, format='json')

    def test_the_expected_time_of_the_test(self):
        build = ModelBuild.all_objects.get(build_id=self.start()['build_id'])
        minutes = lambda: (pipeline.test_ready_at(build) - timezone.now()).total_seconds() / 60  # noqa: E731
        self.assertAlmostEqual(minutes(), build.plan['writing']['test_minutes'][1], delta=0.1)
        self.assertIsNotNone(self.client.get(f'/api/v1/model-builds/{build.build_id}/').data['test_ready_at'])
        build.status = 'running'
        build.steps[0]['started_at'] = (timezone.now() - timedelta(minutes=4)).isoformat()
        build.test_examples = [{'status': 'verified'}] * 10 + [{'status': 'rejected'}] * 2
        self.assertAlmostEqual(minutes(), 8, delta=0.1)  # 10 of 30 kept in 4 minutes
        build.step = 'approve'
        self.assertIsNone(pipeline.test_ready_at(build))

    def test_a_blind_test_is_filled_up_when_reviewers_drop_cases(self):
        chat, count = fake_chat(), []

        def picky(messages, max_tokens, temperature):
            if 'careful reviewer' in messages[0]['content'] and 'Be strict' in messages[0]['content']:
                count.append(1)
                if len(count) % 3 == 0:
                    return 'LABEL: unclear\nREASON: no'
            return chat(messages, max_tokens, temperature)
        self.teacher(picky)
        build = self.open_test()
        self.assertEqual(sorted(case['expected'] for case in build.test_cases), sorted(['billing', 'bugs', 'other'] * 10))
        self.assertEqual(blind_test.numbered(build.test_cases), build.test_cases)
