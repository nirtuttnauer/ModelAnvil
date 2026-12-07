"""Tool-call approvals: ask before dispatch, honor standing rules, and keep every decision in the trace."""
import json
from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.runners import tool_jobs as tools, tool_runtime as runtime
from modelanvil.runners.models import ToolApprovalRule
from modelanvil.runners.test_tool_jobs import ToolRecoveryTests

CALL = '<tool_call>{"name":"add","arguments":{"a":17,"b":25}}</tool_call>'
MCP_RESULT = {'status': 'completed', 'protocol': {'protocol_version': tools.mcp.PROTOCOL},
              'result': {'is_error': False, 'content': [{'type': 'text', 'text': '42'}], 'structured_content': {'sum': 42}}}


def report(content):
    return {'finish_reason': 'stop', 'content': content, 'usage': {'completion_tokens': 8}, 'wall_seconds': 1}


class ToolApprovalTests(TestCase):
    setUp = ToolRecoveryTests.setUp
    version = ToolRecoveryTests.version
    run_job = ToolRecoveryTests.run_job

    def ask_request(self):
        job, record, worker, reservation, frozen = ToolRecoveryTests.request(self)
        frozen = {**frozen, 'approval': 'ask', 'catalog': {**frozen['catalog'], 'servers': {'fixture': {'catalog_digest': 'c', 'configuration_signature': 's'}}}}
        record.configuration['frozen'] = frozen
        record.principal_id = 'owner'
        record.input_digest = tools.digest(frozen)
        record.save()
        job.payload['input_digest'] = record.input_digest
        job.save()
        return job, record, worker, frozen

    def answer_with(self, record, decision):
        def sleep(_seconds):
            record.refresh_from_db()
            waiting = record.configuration['awaiting_approval']
            self.assertEqual(waiting['call']['name'], 'add')
            tools.decide(record, principal='owner', call_id=waiting['id'], decision=decision)
        return patch.object(tools.time, 'sleep', side_effect=sleep)

    def validate(self, record):
        # Mock generation reports carry no native source evidence; that check has its own tests.
        with patch.object(runtime, 'validate_report'):
            return tools.validate_trace(record)

    def kinds(self, record):
        record.refresh_from_db()
        return [event['kind'] for event in record.configuration['trace']]

    def test_approved_call_runs_after_the_owner_answers(self):
        job, record, worker, frozen = self.ask_request()
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('17 plus 25 is 42.')]), \
                patch.object(tools.mcp, 'call', return_value=dict(MCP_RESULT)) as dispatch, self.answer_with(record, 'approve'):
            self.run_job(job, worker, frozen)
        dispatch.assert_called_once()
        self.assertEqual(self.kinds(record), ['model', 'approval_requested', 'approval', 'tool_started', 'tool_result', 'model', 'answer'])
        self.assertIsNone(record.configuration['awaiting_approval'])
        self.assertTrue(self.validate(record)['answer'])
        self.assertFalse(ToolApprovalRule.all_objects.exists())

    def test_denied_call_never_dispatches_and_the_model_answers_without_it(self):
        job, record, worker, frozen = self.ask_request()
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('I could not run the add tool.')]) as generate, \
                patch.object(tools.mcp, 'call') as dispatch, self.answer_with(record, 'deny'):
            self.run_job(job, worker, frozen)
        dispatch.assert_not_called()
        self.assertEqual(self.kinds(record), ['model', 'approval_requested', 'approval', 'tool_denied', 'model', 'answer'])
        denial = generate.call_args_list[1].args[1][-1]
        self.assertEqual(denial['role'], 'tool')
        self.assertTrue(json.loads(denial['content'])['denied'])
        self.assertTrue(self.validate(record)['answer'])

    def test_always_saves_a_rule_that_skips_the_question_next_time(self):
        job, record, worker, frozen = self.ask_request()
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('42.')]), \
                patch.object(tools.mcp, 'call', return_value=dict(MCP_RESULT)), self.answer_with(record, 'always'):
            self.run_job(job, worker, frozen)
        rule = ToolApprovalRule.all_objects.get()
        self.assertEqual((rule.principal_id, rule.binding, rule.tool_name), ('owner', 'fixture', 'add'))
        job, record, worker, frozen = self.ask_request()
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('42.')]), \
                patch.object(tools.mcp, 'call', return_value=dict(MCP_RESULT)) as dispatch, \
                patch.object(tools.time, 'sleep', side_effect=AssertionError('Should not wait')):
            self.run_job(job, worker, frozen)
        dispatch.assert_called_once()
        record.refresh_from_db()
        self.assertEqual(record.configuration['trace'][1], {'kind': 'approval', 'id': 'call_0_0', 'decision': 'always', 'source': 'rule'})

    def test_unanswered_requests_time_out_as_denials(self):
        job, record, worker, frozen = self.ask_request()
        clock = iter([0, 0, tools.APPROVAL_SECONDS + 1, tools.APPROVAL_SECONDS + 2, tools.APPROVAL_SECONDS + 3])
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('Not checked.')]), \
                patch.object(tools.mcp, 'call') as dispatch, patch.object(tools.time, 'sleep'), \
                patch.object(tools.time, 'monotonic', side_effect=lambda: next(clock)):
            self.run_job(job, worker, frozen)
        dispatch.assert_not_called()
        record.refresh_from_db()
        self.assertIn({'kind': 'approval', 'id': 'call_0_0', 'decision': 'timeout', 'source': 'timeout'}, record.configuration['trace'])

    def test_only_the_owner_can_answer_and_only_for_the_waiting_call(self):
        job, record, worker, frozen = self.ask_request()
        record.configuration['awaiting_approval'] = {'id': 'call_0_0', 'call': {'name': 'add', 'arguments': {}}, 'binding': {'kind': 'mcp', 'server_id': 'fixture'}}
        record.save()
        with self.assertRaises(PermissionError):
            tools.decide(record, principal='someone-else', call_id='call_0_0', decision='approve')
        with self.assertRaises(ValueError):
            tools.decide(record, principal='owner', call_id='call_0_1', decision='approve')
        with self.assertRaises(ValueError):
            tools.decide(record, principal='owner', call_id='call_0_0', decision='maybe')

    def test_a_dispatch_without_approval_fails_trace_validation(self):
        job, record, worker, frozen = self.ask_request()
        with patch.object(runtime, 'generate', side_effect=[report(CALL), report('42.')]), \
                patch.object(tools.mcp, 'call', return_value=dict(MCP_RESULT)), self.answer_with(record, 'approve'):
            self.run_job(job, worker, frozen)
        record.refresh_from_db()
        record.configuration['trace'] = [e for e in record.configuration['trace'] if e['kind'] != 'approval']
        with self.assertRaisesRegex(ValueError, 'approval'):
            self.validate(record)

    def test_interrupted_approval_is_not_resumed(self):
        job, record, worker, frozen = self.ask_request()
        record.configuration['awaiting_approval'] = {'id': 'call_0_0', 'call': {'name': 'add', 'arguments': {}}, 'binding': {'kind': 'mcp', 'server_id': 'fixture'}}
        record.save()
        with patch.object(runtime, 'generate') as generate:
            self.run_job(job, worker, frozen)
        generate.assert_not_called()
        self.assertEqual(job.status, 'failed')


class ToolApprovalApiTests(TestCase):
    setUp = ToolRecoveryTests.setUp
    version = ToolRecoveryTests.version

    def waiting_record(self, principal):
        job, record, worker, reservation, frozen = ToolRecoveryTests.request(self)
        record.principal_id = principal
        record.configuration['awaiting_approval'] = {'id': 'call_0_0', 'call': {'name': 'add', 'arguments': {'a': 1, 'b': 2}},
                                                     'binding': {'kind': 'mcp', 'server_id': 'fixture'}}
        record.save()
        return record

    def test_status_shows_the_waiting_call_and_the_owner_answers_it(self):
        record = self.waiting_record(str(self.key.pk))
        status = self.client.get(f'/api/v1/tools/jobs/{record.request_id}/').json()
        self.assertEqual(status['awaiting_approval'], {'id': 'call_0_0', 'name': 'add', 'arguments': {'a': 1, 'b': 2}, 'kind': 'mcp', 'target': 'fixture'})
        self.assertTrue(status['can_approve'])
        self.assertEqual(status['approval'], 'auto')
        url = f'/api/v1/tools/jobs/{record.request_id}/approval/'
        self.assertEqual(self.client.post(url, {'call_id': 'call_0_0'}, format='json').status_code, 400)
        self.assertEqual(self.client.post(url, {'call_id': 'call_0_0', 'decision': 'always'}, format='json').status_code, 200)
        record.refresh_from_db()
        self.assertEqual(record.configuration['approvals'], {'call_0_0': 'always'})
        rules = self.client.get('/api/v1/tools/approval-rules/').json()
        self.assertEqual([(r['binding'], r['tool_name']) for r in rules], [('fixture', 'add')])
        self.assertEqual(self.client.post(f"/api/v1/tools/approval-rules/{rules[0]['id']}/delete/", {}, format='json').status_code, 204)
        self.assertEqual(self.client.get('/api/v1/tools/approval-rules/').json(), [])
        self.assertEqual(self.client.post(f"/api/v1/tools/approval-rules/{rules[0]['id']}/delete/", {}, format='json').status_code, 404)

    def test_another_person_cannot_answer(self):
        record = self.waiting_record('someone-else')
        self.assertFalse(self.client.get(f'/api/v1/tools/jobs/{record.request_id}/').json()['can_approve'])
        response = self.client.post(f'/api/v1/tools/jobs/{record.request_id}/approval/', {'call_id': 'call_0_0', 'decision': 'approve'}, format='json')
        self.assertEqual(response.status_code, 403)
