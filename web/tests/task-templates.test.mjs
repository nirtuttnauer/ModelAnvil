import test from 'node:test';
import assert from 'node:assert/strict';
import { TASK_TEMPLATES, TEMPLATE_GROUPS, templatesIn, untouched } from '../src/api/task-templates.ts';
import { briefProblem } from '../src/api/teacher-data.ts';

test('every template is a complete, valid teacher brief', () => {
  const ids = new Set();
  for (const t of TASK_TEMPLATES) {
    assert.ok(!ids.has(t.id), `duplicate ${t.id}`); ids.add(t.id);
    assert.ok(TEMPLATE_GROUPS.includes(t.group));
    assert.equal(briefProblem({ mode: t.mode, task: t.task, rules: t.rules, count: 12, offTopicShare: 0 }), '', t.id);
    assert.ok(t.task.length <= 1500 && t.rules.length <= 2000);
    if (t.mode === 'guardrail') assert.match(t.rules, /violation/i, t.id);
  }
  assert.equal(TEMPLATE_GROUPS.reduce((n, g) => n + templatesIn(g).length, 0), TASK_TEMPLATES.length);
});

test('knows when switching templates would discard typed text', () => {
  assert.equal(untouched('', ''), true);
  assert.equal(untouched(TASK_TEMPLATES[0].task, TASK_TEMPLATES[0].rules), true);
  assert.equal(untouched(TASK_TEMPLATES[0].task + ' for Acme', TASK_TEMPLATES[0].rules), false);
});
