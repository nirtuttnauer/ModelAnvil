import test from 'node:test';
import assert from 'node:assert/strict';
import { PREVIEW_CSP, clampHeight, previewDocument, previewKind } from '../src/api/response-preview.ts';
test('only HTML and SVG blocks get previews', () => {
  assert.equal(previewKind('html', '<p>x</p>'), 'html');
  assert.equal(previewKind('svg', '<svg></svg>'), 'svg');
  assert.equal(previewKind('xml', '<?xml version="1.0"?>\n<svg viewBox="0 0 1 1"></svg>'), 'svg');
  assert.equal(previewKind('xml', '<note/>'), null);
  assert.equal(previewKind('python', '<svg>'), null);
  assert.equal(previewKind('Code', '<svg width="1"></svg>'), 'svg');
});
test('every preview carries the network-blocking policy', () => {
  for (const doc of [previewDocument('svg', '<svg/>', 't'), previewDocument('html', '<p>x</p>', 't'), previewDocument('html', '<html><head><title>x</title></head><body></body></html>', 't')]) {
    assert.ok(doc.includes(PREVIEW_CSP)); assert.match(PREVIEW_CSP, /default-src 'none'/);
    assert.ok(doc.includes('modelanvilPreview'));
  }
  const full = previewDocument('html', '<html><head><title>x</title></head></html>', 't');
  assert.ok(full.indexOf('Content-Security-Policy') < full.indexOf('<title>'));
});
test('reported heights are clamped', () => {
  assert.equal(clampHeight(40), 120); assert.equal(clampHeight(5000), 640); assert.equal(clampHeight(300.4), 300); assert.equal(clampHeight('x'), null);
});
