import json
from unittest import TestCase

from modelanvil.data.dataset_health import health_report, normalize, split_row
from modelanvil.data.training_import import inspect_training_source


def chat(prompt, reply):
    return {'blocks': [{'role': 'user', 'text': prompt}, {'role': 'assistant', 'text': reply}]}


def codes(report):
    return {issue['code']: issue for issue in report['issues']}


class DatasetHealthTests(TestCase):
    def test_normalize_ignores_case_spacing_and_punctuation(self):
        self.assertEqual(normalize('  Hello,   World! '), 'hello world')

    def test_split_row_keeps_earlier_turns_as_input(self):
        row = {'blocks': [{'role': 'system', 'text': 'Be brief.'}, {'role': 'user', 'text': 'Hi'}, {'role': 'assistant', 'text': 'Hello'},
                          {'role': 'user', 'text': 'Bye'}, {'role': 'assistant', 'text': 'See you'}]}
        self.assertEqual(split_row(row), ('Be brief.\nHi\nBye\nHello', 'See you'))
        self.assertEqual(split_row({'blocks': [{'text': 'plain text'}]}), ('', 'plain text'))

    def test_same_input_with_different_reply_is_a_conflict(self):
        report = health_report([(1, chat('Is the sky blue?', 'yes')), (2, chat('is the sky blue', 'Yes.')), (3, chat('Is the sky blue?', 'no'))])
        issue = codes(report)['conflicting_replies']
        self.assertEqual(issue['count'], 1)
        self.assertEqual(issue['examples'][0], {'row': 3, 'conflicts_with': 1, 'message': 'same input as row 1, different reply'})
        self.assertNotIn('near_duplicates', codes(report))  # Conflicts are not reported twice.

    def test_near_copies_are_found_but_distinct_examples_are_not(self):
        base = 'Summarize the quarterly report for the finance team in two short sentences please'
        rows = [(1, chat(base, 'Revenue grew and costs fell.')), (2, chat(base + ' now', 'Revenue grew and costs fell.')),
                (3, chat('Translate good morning into French', 'Bonjour'))]
        issue = codes(health_report(rows))['near_duplicates']
        self.assertEqual(issue['examples'], [{'row': 2, 'similar_to': 1, 'message': 'nearly the same as row 1'}])

    def test_reply_that_repeats_the_input_is_flagged(self):
        issue = codes(health_report([(4, chat('Fix this sentence.', 'fix this sentence'))]))['echo_replies']
        self.assertEqual(issue['rows'], [4])

    def test_label_balance_and_rare_labels(self):
        rows = [(n, chat(f'Message number {n} about billing', 'spam' if n <= 17 else 'ok')) for n in range(1, 20)]
        rows.append((20, chat('Message number 20 about refunds', 'unsure')))
        report = health_report(rows)
        self.assertEqual(report['labels'][0], {'label': 'spam', 'count': 17})
        self.assertIn('85%', codes(report)['label_imbalance']['message'])
        self.assertIn('"ok", "unsure" have fewer than 3', codes(report)['rare_labels']['message'])

    def test_long_free_text_replies_are_not_treated_as_labels(self):
        rows = [(n, chat(f'Question {n}', f'A full sentence answer that explains item {n}')) for n in range(12)]
        self.assertIsNone(health_report(rows)['labels'])

    def test_length_summary_counts_examples_over_the_short_window(self):
        report = health_report([(1, chat('short', 'reply')), (2, chat('x' * 800, 'y'))])
        self.assertEqual(report['length']['over_window'], 1)
        self.assertEqual(report['length']['max_tokens'], 200)

    def test_validation_report_includes_health_and_skips_exact_duplicates(self):
        records = [{'prompt': 'Is 2 even?', 'response': 'yes'}, {'prompt': 'Is 2 even?', 'response': 'yes'},
                   {'prompt': 'Is 2 even?', 'response': 'no'}, {'prompt': 'Is 3 even?', 'response': 'no'}]
        report = inspect_training_source(json.dumps(records).encode())['validation']
        self.assertEqual(report['duplicate_rows'], 1)
        self.assertEqual(report['health']['conflicting_rows'], 1)
        self.assertEqual(codes(report)['conflicting_replies']['rows'], [3])
        self.assertTrue(report['can_prepare'])
        self.assertTrue(all(issue['severity'] == 'warning' for issue in report['issues']))

    def test_a_thousand_rows_stay_fast(self):
        import time
        rows = [(n, chat(f'Write a haiku about topic {n} and season {n % 4}', f'Line one {n} line two line three')) for n in range(1000)]
        started = time.monotonic()
        health_report(rows)
        self.assertLess(time.monotonic() - started, 5)


class DropSourceRowsTests(TestCase):
    def drop(self, raw, rows):
        from modelanvil.data.training_import import drop_source_rows
        return drop_source_rows(raw, rows)

    def test_jsonl_keeps_other_lines_exactly(self):
        raw = b'{"prompt":"a","response":"1"}\n\n{"prompt":"b", "response":"2"}\n{"prompt":"c","response":"3"}\n'
        self.assertEqual(self.drop(raw, [2]), ('{"prompt":"a","response":"1"}\n{"prompt":"c","response":"3"}\n', 'application/x-ndjson'))

    def test_json_array_and_csv_with_quoted_newlines(self):
        content, media = self.drop(json.dumps([{'prompt': 'a', 'response': '1'}, {'prompt': 'b', 'response': '2'}]).encode(), [1])
        self.assertEqual((json.loads(content), media), ([{'prompt': 'b', 'response': '2'}], 'application/json'))
        raw = b'Prompt,Response\n"line one\nline two",1\nsecond,2\n'
        self.assertEqual(self.drop(raw, [2]), ('Prompt,Response\n"line one\nline two",1\n', 'text/csv'))

    def test_rows_are_checked(self):
        from modelanvil.data.source_import import SourceImportError
        raw = b'{"prompt":"a","response":"1"}\n'
        for rows in ([], [0], [2], ['1'], [True], 'x'):
            with self.assertRaises(SourceImportError):
                self.drop(raw, rows)

    def test_health_lists_every_fixable_row(self):
        rows = [(n, chat('Same question', f'answer {n}')) for n in range(1, 9)]
        self.assertEqual(health_report(rows)['fixable'], {'conflicting_replies': [2, 3, 4, 5, 6, 7, 8]})
