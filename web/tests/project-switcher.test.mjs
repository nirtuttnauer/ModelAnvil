import assert from 'node:assert/strict';
import test from 'node:test';
import { filterProjects } from '../src/components/shell/project-switcher-data.ts';

const projects = [
  { id: '1', name: 'Support bot', description: 'Tickets' },
  { id: '2', name: 'Voice tuning' },
  { id: '3', name: 'Support triage' },
];

test('an empty search lists every project in order', () => {
  assert.deepEqual(filterProjects(projects, '  ').map(p => p.id), ['1', '2', '3']);
});

test('every word must match the name or description, case ignored', () => {
  assert.deepEqual(filterProjects(projects, 'support').map(p => p.id), ['1', '3']);
  assert.deepEqual(filterProjects(projects, 'SUPPORT tick').map(p => p.id), ['1']);
  assert.deepEqual(filterProjects(projects, 'nothing'), []);
});
