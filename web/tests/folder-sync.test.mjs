import test from 'node:test';
import assert from 'node:assert/strict';
import { folderSyncSummary } from '../src/api/folder-sync.ts';

test('folder sync summaries say what changed and when nothing did', () => {
  assert.equal(folderSyncSummary(undefined), 'Not synced yet.');
  assert.equal(folderSyncSummary({}), 'Not synced yet.');
  assert.equal(folderSyncSummary({ files: 3, unchanged: 3, index_built: false, added: [], changed: [], removed: [] }), 'No changes across 3 files.');
  assert.equal(folderSyncSummary({ files: 4, added: ['a.md'], changed: ['b.md', 'c.md'], removed: [], index_built: true, chunk_count: 12, skipped_count: 1 }),
    '1 added, 2 changed; new index with 12 chunks from 4 files, 1 file skipped.');
  assert.equal(folderSyncSummary({ files: 1, added: [], changed: [], removed: [], index_built: true, chunk_count: 1 }), 'Rebuilt; new index with 1 chunk from 1 file.');
});
