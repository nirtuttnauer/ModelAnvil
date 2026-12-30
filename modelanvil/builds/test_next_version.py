"""The next version of a model: which rows it trains on, what it is compared with, and who decides that it goes live."""
import copy
import uuid
from collections import Counter
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil.builds import asking, needs, pipeline, progress, verdicts
from modelanvil.builds import tests as flow
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.next_version import BOTH, CORRECTION, EARLIER, combine


def old(number, message, answer='billing', group=None, **mark):
    return {'row': number, 'id': f's{number}', 'input': message, 'answer': answer, 'group': group or f'g{number}', 'reserved': False,
            'conversation': False, 'mark': {'by': 'teacher', 'teacher': 'small', **mark}}


def fix(number, message, answer='bugs', turns=1):
    return {'id': f'f{number}', 'input': message, 'answer': answer, 'turns': turns}


ROWS = [old(1, 'My card was charged twice this month'), old(2, 'The page is blank after login', 'bugs'), old(3, 'Where can I see my invoices')]


class CombineTests(SimpleTestCase):
    def combine(self, fixes=(), rows=ROWS, tested=(), settled=None, sorting=True, room=200):
        before = copy.deepcopy((rows, fixes))
        made = combine(rows, fixes, version=1, tested=tested, settled=settled or {}, sorting=sorting, fits=lambda row: len(row['input']) <= room)
        self.assertEqual((rows, fixes), before)  # it changes nothing it was given
        return made

    def messages(self, made):
        return {row['input']: row['answer'] for row in made['rows']}

    def test_new_corrections_join_the_rows_and_every_row_has_a_source(self):
        made = self.combine([fix(1, 'Export button does nothing')])
        self.assertEqual(self.messages(made), {**{row['input']: row['answer'] for row in ROWS}, 'Export button does nothing': 'bugs'})
        self.assertEqual([row['source'] for row in made['rows']],
                         [*({'kind': 'version', 'version': 1, 'row': f's{n}'} for n in (1, 2, 3)), {'kind': 'fix', 'id': 'f1'}])
        self.assertEqual((made['included'], made['replaced'], made['conflicts'], made['left_out']), (['f1'], [], [], []))
        self.assertEqual(made['rows'][-1]['mark'], {'by': 'corrected'})

    def test_a_contradiction_waits_for_a_person(self):
        wrong = [fix(1, 'my card was charged twice this month!')]
        open_ = self.combine(wrong)
        self.assertEqual([(c['fix'], c['same'], c['choice'], c['earlier'][0]['answer']) for c in open_['conflicts']], [('f1', True, None, 'billing')])
        self.assertEqual((len(open_['rows']), open_['included']), (3, []))
        replaced = self.combine(wrong, settled={'f1': CORRECTION})
        self.assertEqual([(row['source']['row'], row['by'], row['answer']) for row in replaced['replaced']], [('s1', 'f1', 'billing')])
        self.assertEqual(self.messages(replaced)['my card was charged twice this month!'], 'bugs')
        self.assertEqual((len(replaced['rows']), replaced['rows'][-1]['mark']), (3, {'by': 'corrected', 'teacher': 'small'}))
        kept = self.combine(wrong, settled={'f1': EARLIER})
        self.assertEqual((self.messages(kept), kept['included'], kept['left_out'][0]['reason']), ({row['input']: row['answer'] for row in ROWS}, [], 'earlier_kept'))
        self.assertIsNone(self.combine(wrong, settled={'f1': BOTH})['conflicts'][0]['choice'])  # one message can't have two labels

    def test_nearly_the_same_message_can_keep_both_answers_and_stays_in_one_group(self):
        near = [fix(1, 'My debit card was charged twice this month')]
        self.assertFalse(self.combine(near)['conflicts'][0]['same'])
        both = self.combine(near, settled={'f1': BOTH})
        self.assertEqual((len(both['rows']), both['rows'][-1]['group'], both['replaced']), (4, 'g1', []))
        replies = self.combine([fix(1, near[0]['input'], 'We refund it within two days.')], sorting=False)
        self.assertEqual((replies['conflicts'], len(replies['rows'])), ([], 4))  # two written replies can both be good

    def test_a_correction_the_rows_already_hold_is_not_added_twice(self):
        made = self.combine([fix(1, 'The page is BLANK after login'), fix(2, 'Export does nothing'), fix(3, 'export does nothing')])
        self.assertEqual((made['included'], len(made['rows'])), (['f1', 'f2', 'f3'], 4))
        self.assertEqual([(row['source']['id'], row['reason']) for row in made['left_out']], [('f1', 'already_there'), ('f3', 'already_there')])

    def test_two_corrections_that_disagree_are_settled_too(self):
        two = [fix(1, 'Export does nothing', 'bugs'), fix(2, 'Export does nothing', 'other')]
        self.assertEqual(self.combine(two)['conflicts'][0]['earlier'][0]['source'], {'kind': 'fix', 'id': 'f1'})
        made = self.combine(two, settled={'f2': CORRECTION})
        self.assertEqual((made['included'], made['replaced'][0]['source']['id'], self.messages(made)['Export does nothing']), (['f2'], 'f1', 'other'))

    def test_nothing_the_blind_test_asks_is_trained_on(self):
        rows = [*ROWS, old(4, 'Something else entirely', group='g1')]
        made = self.combine([fix(1, 'Export does nothing'), fix(2, 'Reset my password please')], rows=rows,
                            tested=['MY CARD was charged twice this month', 'Export does nothing now'])
        self.assertEqual([(row['source'].get('row') or row['source']['id'], row['reason']) for row in made['left_out']],
                         [('s1', 'repeats_test'), ('s4', 'repeats_test'), ('f1', 'repeats_test')])  # the rest of a tested row's group goes with it
        self.assertEqual((len(made['rows']), made['included']), (3, ['f2']))

    def test_what_a_build_cannot_learn_is_left_out_with_a_reason(self):
        made = self.combine([fix(1, 'Export does nothing', turns=2), fix(2, 'x' * 300)])
        self.assertEqual([(row['source']['id'], row['reason']) for row in made['left_out']], [('f1', 'conversation'), ('f2', 'too_long')])
        self.assertEqual((made['included'], len(made['rows'])), ([], 3))


@override_settings(ALLOWED_HOSTS=['testserver'])
class ComparisonTests(TestCase):
    """The scoring step of a next version, with stand-ins for the models."""
    client_setup = flow.BuildFlowTests.setUp
    start, held_back = flow.BuildFlowTests.start, flow.BuildFlowTests.held_back

    def setUp(self):
        self.client_setup()
        self.build, self.live = self.held_back()
        self.cases = [{'id': f'c{n}', 'input': f'[billing] question {n}', 'expected': 'billing', 'target': 'billing', 'author': 'person'} for n in range(1, 41)]
        ModelBuild.all_objects.filter(pk=self.build.pk).update(status='running', step='evaluate', test_cases=self.cases, steps=[
            {**step, 'state': 'pending' if step['id'] in ('evaluate', 'package', 'deploy') else 'done'} for step in self.build.steps])

    def score(self, wrong, *, fixes=(), compared=True, saved=None, stop=None, moves_at=None):
        """Score with each model wrong on some cases: ``{'base': {1, 2}, 'live': ..., 'new': ...}``. Returns the build and what was asked."""
        live = str(self.live.model_version_id)
        asked = []
        result = {'trained_model': 'new', 'base_model': 'base', 'fixes': list(fixes), **({'answers': saved} if saved else {}),
                  **({'compared': {'kind': 'live', 'model': live, 'version': 1}} if compared else {})}
        ModelBuild.all_objects.filter(pk=self.build.pk).update(result=result)

        def chat_with(ctx, model, place=None, **options):
            def chat(messages, limit, temperature):
                side, text = {live: 'live'}.get(model, model), messages[-1]['content']
                if stop is not None and len(asked) == stop:
                    raise progress.Paused
                if moves_at is not None and len(asked) == moves_at:
                    place.update(device=None, moved=True)
                asked.append((side, text, len(messages)))
                return 'bugs' if text in {f'[billing] question {n}' for n in wrong.get(side, ())} | {'too hard'} else 'billing'
            return chat
        with patch.object(asking, 'chat_with', side_effect=chat_with), patch.object(asking, 'gpu_for', return_value='mps:0'), \
             patch.object(needs, 'wait_for_disk'):
            pipeline.advance(self.build.pk)
        return ModelBuild.all_objects.get(pk=self.build.pk), asked

    def test_the_outcome_is_the_new_version_against_the_live_one(self):
        build, asked = self.score({'base': range(1, 31), 'live': range(1, 11), 'new': {40}})
        self.assertEqual(Counter(side for side, *_ in asked), {'base': 40, 'live': 40, 'new': 40})
        self.assertEqual({(side, turns) for side, _, turns in asked}, {('base', 2), ('live', 1), ('new', 1)})  # versions get the bare message, as in use
        seen = verdicts.evaluation_of(build)
        self.assertEqual({key: seen[key] for key in ('outcome', 'against', 'against_version', 'wins', 'losses', 'trained_passed', 'compared_passed', 'base_passed')},
                         {'outcome': 'better', 'against': 'live', 'against_version': 1, 'wins': 10, 'losses': 1, 'trained_passed': 39, 'compared_passed': 30, 'base_passed': 10})
        self.assertEqual((seen['against_base']['wins'], seen['against_base']['losses']), (30, 1))
        lost = [case['id'] for case in build.result['cases'] if case['compared_passed'] and not case['trained_passed']]
        self.assertEqual(lost, ['c40'])  # a gain still shows what it broke
        self.assertIn('Better than the live version: 39 of 40 passed, version 1 30, base model 10. 10 newly right, 1 newly wrong.', progress.step_of(build, 'evaluate')['note'])

    def test_beating_the_base_model_is_not_enough(self):
        build, _ = self.score({'base': range(1, 41), 'new': range(1, 9)})
        seen = verdicts.evaluation_of(build)
        self.assertEqual((seen['outcome'], seen['against_base']['outcome']), ('worse', 'better'))

    def test_a_stopped_comparison_asks_no_question_twice(self):
        build, first = self.score({}, stop=55)
        answers = build.result['answers']
        self.assertEqual({side: len(replies) for side, replies in answers.items()}, {'base': 40, 'compared': 15, 'trained': 0})
        build, rest = self.score({}, saved=answers)
        self.assertEqual((len(first) + len(rest), len({(side, text) for side, text, _ in first + rest})), (120, 120))
        self.assertEqual((build.step, 'answers' in build.result), ('package', False))

    def test_every_model_starts_over_when_the_computer_moves_to_the_cpu(self):
        _, asked = self.score({}, moves_at=90)
        self.assertEqual(Counter(side for side, *_ in asked[91:]), {'base': 40, 'live': 40, 'new': 40})

    def test_learned_corrections_are_counted_apart(self):
        fixes = [{'id': 'f1', 'input': 'Refund me', 'answer': 'billing'}, {'id': 'f2', 'input': 'too hard', 'answer': 'billing'}]
        without = verdicts.evaluation_of(self.score({'live': range(1, 4)})[0])
        self.score_it_again()
        build, asked = self.score({'live': range(1, 4)}, fixes=fixes)
        self.assertEqual((build.result['learned']['asked'], build.result['learned']['right']), (2, 1))
        self.assertEqual([row['trained_passed'] for row in build.result['learned']['cases']], [True, False])
        self.assertEqual(verdicts.evaluation_of(build), without)
        self.assertEqual([side for side, *_ in asked[-2:]], ['new', 'new'])

    def score_it_again(self):
        steps = ModelBuild.all_objects.get(pk=self.build.pk).steps
        ModelBuild.all_objects.filter(pk=self.build.pk).update(status='running', step='evaluate', steps=steps)

    def test_a_deleted_live_model_leaves_the_base_model_to_compare_with(self):
        self.live.model_version_id = uuid.uuid4()  # what the build saved is not there any more
        build, asked = self.score({'base': range(1, 31)}, saved={'base': ['billing'] * 40, 'compared': ['billing'], 'trained': []})
        seen = verdicts.evaluation_of(build)
        self.assertEqual((seen['against'], 'compared_passed' in seen, Counter(side for side, *_ in asked)), ('base', False, {'new': 40}))
        self.assertTrue(build.result['compared']['missing'])
