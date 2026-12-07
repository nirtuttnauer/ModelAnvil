import test from 'node:test';
import assert from 'node:assert/strict';
import { formatMoney, formatRate, priceProblem, projectedCost } from '../src/api/training-costs.ts';

const economics = { running: true, wall_seconds: 1800, engine_seconds: 1500, training_pairs: 90000, tokens_per_second: 60, seconds_per_step: 3,
  price: { price_per_hour: 1.2, currency: 'USD', effective_from: '2000-01-01T00:00:00Z', revision: 'r' }, cost: 0.6, currency: 'USD', cost_note: '' };

test('money, rates and projections read plainly', () => {
  assert.equal(formatMoney(0.6, 'USD').replace(/\s/g, ''), '$0.60');
  assert.equal(formatMoney(0.042, 'USD').replace(/\s/g, ''), '$0.042');
  assert.equal(formatMoney(null, 'USD'), 'Unknown');
  assert.equal(formatRate(60), '60.0 tokens/s');
  assert.equal(formatRate(1234.5), '1,235 tokens/s');
  assert.equal(formatRate(null), 'Not measured');
  assert.ok(Math.abs(projectedCost(economics, 1800) - 1.2) < 1e-9);
  assert.equal(projectedCost({ ...economics, price: null }, 1800), null);
  assert.equal(projectedCost(economics, null), null);
});

test('price input is checked before saving', () => {
  assert.equal(priceProblem('1.20', 'USD'), '');
  assert.match(priceProblem('', 'USD'), /Enter/);
  assert.match(priceProblem('-1', 'USD'), /between/);
  assert.match(priceProblem('1', 'US'), /three-letter/);
});
