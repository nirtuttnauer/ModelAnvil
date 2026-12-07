import test from 'node:test';
import assert from 'node:assert/strict';
import { latestSearch } from '../src/api/research.ts';

test('the newest web search step stays visible after later fetches', () => {
  const first = { operation: 'search', query: 'old', provider: 'SearXNG', results: [] };
  const second = { operation: 'search', query: 'new', provider: 'SearXNG', results: [{ rank: 1, title: 'A', url: 'https://a.example/', origin: 'https://a.example', snippet: '', fetchable: true }] };
  assert.equal(latestSearch([first, { operation: 'fetch', urls: ['https://a.example/'] }, second, { operation: 'fetch' }]), second);
  assert.equal(latestSearch([{ operation: 'fetch' }]), null);
  assert.equal(latestSearch([{ operation: 'search', results: 'not a list' }]), null);
  assert.equal(latestSearch([]), null);
});
