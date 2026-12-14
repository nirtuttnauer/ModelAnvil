import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// Integration seam guard; real browser/API acceptance is run separately.
test('the dataset navigation mounts the real page and does not fetch source snapshots', () => {
  const source = [
    readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8'),
    readFileSync(new URL('../src/app/navigation.ts', import.meta.url), 'utf8'),
    readFileSync(new URL('../src/app/PageRouter.tsx', import.meta.url), 'utf8'),
  ].join('\n');
  assert.match(source, /import\(['"]\.\.?\/pages\/DatasetsPage['"]\)/);
  assert.match(source, /<DatasetsPage\s+key=\{scopeKey\}\s+token=\{token\}\s+refreshKey=\{datasetRefreshKey \+ liveTick\}/);
  assert.doesNotMatch(source, /name:\s*'Datasets'[^\n]*source-snapshots/);
  assert.match(source, /if\s*\(page === 'Datasets'\)/);
});
