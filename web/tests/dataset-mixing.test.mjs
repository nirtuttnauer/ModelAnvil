import test from 'node:test';
import assert from 'node:assert/strict';
import { plannedShares, mixNotes, mixRequest } from '../src/api/dataset-mixing.ts';

const components = [{ revision: 1, label: 'Support v2', weight: 3, trainRows: 400 }, { revision: 2, label: 'General chat v1', weight: 1, trainRows: 2000 }];

test('planned shares follow the weights and add up exactly', () => {
  assert.deepEqual(plannedShares(components, 1000), [{ label: 'Support v2', rows: 750, share: 0.75 }, { label: 'General chat v1', rows: 250, share: 0.25 }]);
  const three = plannedShares([...components, { revision: 3, label: 'c', weight: 1, trainRows: 10 }], 100);
  assert.equal(three.reduce((sum, item) => sum + item.rows, 0), 100);
  assert.equal(plannedShares(components, null).reduce((sum, item) => sum + item.rows, 0), 2400);
  assert.deepEqual(plannedShares([], 10), []);
});

test('notes explain shortfalls, repeats, duplicates and leak removals', () => {
  const notes = mixNotes({ train_rows: 10, validation_rows: 1, test_rows: 1, duplicates_removed: 2, held_out_overlap_removed: 1, curriculum: 'shuffle', shares: {},
    sources: [{ label: 'a', name: 'Support v2', weight: 3, available: 10, requested: 30, used: 20, repeated: 10, shortfall: 10 },
              { label: 'b', name: 'General v1', weight: 1, available: 99, requested: 10, used: 10, repeated: 0, shortfall: 0 }] });
  assert.match(notes[0], /only 10 training rows/);
  assert.match(notes[1], /repeats 10 rows/);
  assert.match(notes[2], /2 exact duplicates/);
  assert.match(notes[3], /was removed so evaluation stays honest/);
});

test('request body matches the API', () => {
  assert.deepEqual(mixRequest(components, { total: 800, curriculum: 'short_to_long', maxRepeat: 2 }),
    { components: [{ dataset_revision: 1, weight: 3 }, { dataset_revision: 2, weight: 1 }], total_train: 800, curriculum: 'short_to_long', max_repeat: 2 });
  assert.equal('total_train' in mixRequest(components, { total: null, curriculum: 'shuffle', maxRepeat: 1 }), false);
});
