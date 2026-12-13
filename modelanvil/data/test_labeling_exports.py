import json
from unittest import TestCase

from modelanvil.data import labeling_exports as exports
from modelanvil.data.publication import prepare_source
from modelanvil.data.source_import import SourceImportError
from modelanvil.data.training_import import drop_source_rows, inspect_training_source, source_records, training_records


def ls_choice(label, *, ground_truth=False, cancelled=False, control='sentiment'):
    return {'ground_truth': ground_truth, 'was_cancelled': cancelled,
            'result': [{'type': 'choices', 'from_name': control, 'to_name': 'text', 'value': {'choices': [label]}}]}


def ls_task(number, *annotations, text=None, predictions=()):
    return {'id': number, 'data': {'text': text if text is not None else f'Review {number} of the phone'},
            'annotations': list(annotations), 'predictions': list(predictions)}


class LabelStudioTests(TestCase):
    def test_human_labels_become_prompt_response_records(self):
        tasks = [ls_task(i, ls_choice('Positive' if i % 2 else 'Negative')) for i in range(4)]
        records, summary = exports.convert(tasks, exports.detect(tasks))
        self.assertEqual(summary['tool'], 'label_studio')
        self.assertEqual(summary['question'], 'sentiment')
        self.assertEqual(records[1], {'prompt': 'Review 1 of the phone', 'response': 'Positive', 'source_task': 2})

    def test_predictions_cancelled_and_split_votes_are_left_out(self):
        prediction = {'result': ls_choice('Positive')['result']}
        tasks = [ls_task(1, ls_choice('Positive')),
                 ls_task(2, predictions=[prediction]),                               # model draft only
                 ls_task(3, ls_choice('Positive', cancelled=True)),                  # skipped by the annotator
                 ls_task(4, ls_choice('Positive'), ls_choice('Negative')),           # tie
                 ls_task(5, ls_choice('Neutral', ground_truth=True), ls_choice('Positive'), ls_choice('Positive')),
                 ls_task(6, ls_choice('Negative'), ls_choice('Negative'), ls_choice('Positive'))]
        records, summary = exports.convert(tasks, exports.LABEL_STUDIO)
        self.assertEqual([(r['source_task'], r['response']) for r in records], [(1, 'Positive'), (5, 'Neutral'), (6, 'Negative')])
        self.assertEqual((summary['left_out_unlabeled'], summary['left_out_disagreement']), (2, 1))
        self.assertIn('Left out 2 tasks with no human label', summary['message'])
        self.assertIn('Left out 1 task where the people who labeled it disagreed', summary['message'])

    def test_spans_text_areas_and_the_busiest_question(self):
        spans = {'result': [
            {'type': 'labels', 'from_name': 'ner', 'to_name': 'text', 'value': {'start': 13, 'end': 21, 'text': 'Tel Aviv', 'labels': ['LOC']}},
            {'type': 'labels', 'from_name': 'ner', 'to_name': 'text', 'value': {'start': 0, 'end': 3, 'text': 'Nir', 'labels': ['PER']}}]}
        tasks = [ls_task(1, spans, text='Nir moved to Tel Aviv'), ls_task(2, spans, text='Nir moved to Tel Aviv again'),
                 ls_task(3, ls_choice('Positive'))]
        records, summary = exports.convert(tasks, exports.LABEL_STUDIO)
        self.assertEqual(summary['question'], 'ner')
        self.assertEqual(records[0]['response'], 'Nir: PER\nTel Aviv: LOC')
        self.assertEqual(summary['other_questions'], ['sentiment'])
        answer = {'result': [{'type': 'textarea', 'from_name': 'summary', 'to_name': 'text', 'value': {'text': ['Short and kind.']}}]}
        records, _ = exports.convert([ls_task(1, answer)], exports.LABEL_STUDIO)
        self.assertEqual(records[0]['response'], 'Short and kind.')

    def test_input_prefers_the_labeled_field_and_skips_media_links(self):
        task = {'data': {'title': 'Ignored title', 'body': 'The text that was labeled', 'image': 'https://example.com/a.png'},
                'annotations': [{'result': [{'type': 'choices', 'from_name': 'topic', 'to_name': 'body', 'value': {'choices': ['Billing']}}]}]}
        records, _ = exports.convert([task], exports.LABEL_STUDIO)
        self.assertEqual(records[0]['prompt'], 'The text that was labeled')

    def test_an_export_with_no_human_labels_says_so(self):
        tasks = [ls_task(1, predictions=[{'result': ls_choice('Positive')['result']}])]
        with self.assertRaisesRegex(SourceImportError, 'has a human label'):
            source_records(json.dumps(tasks).encode())


class ArgillaTests(TestCase):
    def test_nested_records_use_submitted_responses_only(self):
        records = [
            {'id': 'a', 'fields': {'text': 'hello there'}, 'status': 'completed', 'suggestions': {'label': {'value': 'other'}},
             'responses': {'label': [{'value': 'greeting', 'user_id': 'u1', 'status': 'submitted'},
                                     {'value': 'other', 'user_id': 'u2', 'status': 'draft'}]}},
            {'id': 'b', 'fields': {'text': 'goodbye'}, 'status': 'pending', 'suggestions': {'label': {'value': 'farewell'}}, 'responses': {}}]
        self.assertEqual(exports.detect(records), 'argilla')
        converted, summary = exports.convert(records, exports.ARGILLA)
        self.assertEqual(converted, [{'prompt': 'hello there', 'response': 'greeting', 'source_task': 1}])
        self.assertEqual(summary['left_out_unlabeled'], 1)
        self.assertIn('records from Argilla', summary['message'])

    def test_flat_v2_and_v1_hub_columns(self):
        flat = [{'id': 'a', 'status': 'completed', 'text': 'hello', 'label.responses': ['greeting', 'greeting', 'other'],
                 'label.responses.users': ['u1', 'u2', 'u3'], 'label.responses.status': ['submitted', 'submitted', 'discarded'],
                 'label.suggestion': 'x'},
                {'id': 'b', 'status': 'pending', 'text': 'bye', 'label.responses': None, 'label.suggestion': 'farewell'}]
        self.assertEqual(exports.detect(flat), 'argilla')
        self.assertEqual(exports.convert(flat, exports.ARGILLA)[0], [{'prompt': 'hello', 'response': 'greeting', 'source_task': 1}])
        v1 = [{'text': 'bye', 'label': [], 'label-suggestion': 'farewell', 'label-suggestion-metadata': {}, 'external_id': None, 'metadata': '{}'},
              {'text': 'hello', 'label': [{'user_id': 'u', 'value': 'greeting', 'status': 'submitted'}],
               'label-suggestion': None, 'label-suggestion-metadata': {}, 'external_id': None, 'metadata': '{}'}]
        self.assertEqual(exports.detect(v1), 'argilla')
        self.assertEqual(exports.convert(v1, exports.ARGILLA)[0], [{'prompt': 'hello', 'response': 'greeting', 'source_task': 2}])


class TrainingFileTests(TestCase):
    def setUp(self):
        tasks = [ls_task(i, ls_choice('Positive' if i % 2 else 'Negative')) for i in range(12)] + [ls_task(99)]
        self.raw = json.dumps(tasks).encode()

    def test_ordinary_training_files_are_not_exports(self):
        for records in ([{'prompt': 'a', 'response': 'b'}], [{'messages': [{'role': 'user', 'content': 'x'}]}], [{'text': 'plain'}]):
            self.assertIsNone(exports.detect(records))
        self.assertIsNone(inspect_training_source(b'{"prompt": "a", "response": "b"}\n')['labeling_export'])

    def test_inspection_recommends_prompt_response_and_explains_the_import(self):
        report = inspect_training_source(self.raw)
        self.assertEqual(report['row_count'], 12)
        self.assertEqual(report['recommended_mapping'], {'mode': 'prompt_response', 'prompt_field': 'prompt', 'response_field': 'response'})
        self.assertTrue(report['validation']['can_prepare'])
        self.assertEqual(report['labeling_export']['imported'], 12)
        self.assertTrue(report['labeling_export']['message'].startswith('Imported 12 of 13 tasks from Label Studio'))

    def test_export_trains_and_cleans_like_any_training_file(self):
        rows = training_records(self.raw)
        self.assertEqual([b['role'] for b in rows[0]['blocks']], ['user', 'assistant'])
        self.assertEqual(rows[0]['blocks'][1]['text'], 'Negative')
        prepared, _ = prepare_source(self.raw, source_format='training', dedup={'exact': True, 'near': False})
        self.assertEqual(len(prepared['rows']), 12)
        self.assertEqual(prepared['dropped'], [])
        content, media_type = drop_source_rows(self.raw, [1, 2])
        self.assertEqual(media_type, 'application/json')
        self.assertEqual(len(source_records(content.encode())), 10)

    def test_large_exports_are_read_but_the_example_limit_still_applies(self):
        tasks = [ls_task(i, ls_choice('Positive')) for i in range(1001)]
        with self.assertRaisesRegex(SourceImportError, '1,000'):
            source_records(json.dumps(tasks).encode())
        with self.assertRaisesRegex(exports.ExportError, 'more than 20,000'):
            exports.convert([ls_task(i) for i in range(exports.MAX_TASKS + 1)], exports.LABEL_STUDIO)
