// When the phone helper may work: charging, battery floor, weak chargers and heat (modelanvil/compute/phone/policy.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { COOL_DOWN_MS, DRAIN_POINTS, DrainWatch, HeatWatch, caseSpeed, decide } from '../../modelanvil/compute/phone/policy.js';

const base = { runtimeOk: true, stoppedByUser: false, visible: true, batterySupported: true, charging: true, level: 80, minLevel: 30,
  confirmedPluggedIn: false, coolingUntil: 0, drainingUntil: 0, now: 1_000_000 };

test('works only while charging, on screen and above the battery floor', () => {
  assert.deepEqual(decide(base), { work: true, reason: 'ready' });
  assert.equal(decide({ ...base, charging: false }).reason, 'not_charging');
  assert.equal(decide({ ...base, level: 29 }).reason, 'charging_up');
  assert.equal(decide({ ...base, level: 30 }).reason, 'ready');
  assert.equal(decide({ ...base, visible: false }).reason, 'hidden');
  assert.equal(decide({ ...base, stoppedByUser: true }).reason, 'stopped');
  assert.equal(decide({ ...base, runtimeOk: false }).reason, 'unsupported');
});

test('without a battery reading it asks the person to confirm the charger', () => {
  const noBattery = { ...base, batterySupported: false, charging: null, level: null };
  assert.equal(decide(noBattery).reason, 'confirm_plugged');
  assert.equal(decide({ ...noBattery, confirmedPluggedIn: true }).reason, 'ready');
  assert.equal(decide({ ...noBattery, confirmedPluggedIn: true, visible: false }).reason, 'hidden');
});

test('rest periods win until they end', () => {
  assert.equal(decide({ ...base, coolingUntil: base.now + 1 }).reason, 'cooling');
  assert.equal(decide({ ...base, coolingUntil: base.now }).reason, 'ready');
  assert.equal(decide({ ...base, drainingUntil: base.now + 1, coolingUntil: base.now + 1 }).reason, 'charger_weak');
  assert.ok(COOL_DOWN_MS >= 10 * 60 * 1000);
});

test('a sustained slowdown means rest; one slow case does not', () => {
  const heat = new HeatWatch();
  for (const speed of [10, 11, 10.5]) assert.equal(heat.record('m', speed), false);
  assert.equal(heat.record('m', 6), false); // one slow case
  assert.equal(heat.record('m', 10), false); // recovered: the count starts over
  assert.equal(heat.record('m', 6), false);
  assert.equal(heat.record('m', 6), true); // two in a row below 60% of the best (11)
  assert.equal(heat.record('m', 6), false); // counted afresh after resting
  assert.equal(heat.record('other', 2), false); // a different model has its own best
  assert.equal(heat.record('m', 0), false);
});

test('a battery falling on the charger is noticed only while working', () => {
  const drain = new DrainWatch();
  assert.equal(drain.record(80, true, true), false);
  assert.equal(drain.record(81, true, true), false);
  assert.equal(drain.record(81 - DRAIN_POINTS + 1, true, true), false);
  assert.equal(drain.record(81 - DRAIN_POINTS, true, true), true);
  assert.equal(drain.record(70, true, false), false); // not working: no judgement, peak forgotten
  assert.equal(drain.record(60, false, true), false); // unplugged is handled by the charging rule
  assert.equal(drain.record(65, true, true), false);
});

test('case speed needs enough answer tokens and time', () => {
  assert.equal(caseSpeed({ tokens: [1, 2, 3], answerSeconds: 1 }), null);
  assert.equal(caseSpeed({ tokens: [1, 2, 3, 4], answerSeconds: 0 }), null);
  assert.equal(caseSpeed({ tokens: [1, 2, 3, 4, 5, 6, 7, 8], answerSeconds: 2 }), 4);
});
