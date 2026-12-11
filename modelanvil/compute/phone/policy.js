// When the phone may work (experimental phone helper). Pure functions, tested in Node.
//
// The rules: work only while the page is open and on screen, only while charging (where the
// browser can tell), only above a battery floor, never while the battery falls on the charger,
// and rest when the phone slows down (phones slow themselves down when they get warm; browsers
// do not report temperature, so a sustained drop in speed is the signal).

export const COOL_DOWN_MS = 15 * 60 * 1000;
export const WEAK_CHARGER_MS = 30 * 60 * 1000;
export const SLOWDOWN = 0.6; // a case this much slower than the phone's best for the model counts as slowed down
export const SLOW_CASES = 2; // in a row, before resting
export const DRAIN_POINTS = 2; // battery percentage points lost while "charging" that mean the charger cannot keep up

/**
 * @returns {{work: boolean, reason: string}} reason is one of: ready, unsupported, stopped, hidden,
 *   confirm_plugged, not_charging, charging_up, charger_weak, cooling
 */
export function decide(s) {
  if (!s.runtimeOk) return { work: false, reason: 'unsupported' };
  if (s.stoppedByUser) return { work: false, reason: 'stopped' };
  if (!s.visible) return { work: false, reason: 'hidden' };
  if (s.drainingUntil && s.now < s.drainingUntil) return { work: false, reason: 'charger_weak' };
  if (s.coolingUntil && s.now < s.coolingUntil) return { work: false, reason: 'cooling' };
  if (!s.batterySupported) return s.confirmedPluggedIn ? { work: true, reason: 'ready' } : { work: false, reason: 'confirm_plugged' };
  if (!s.charging) return { work: false, reason: 'not_charging' };
  if (s.level < s.minLevel) return { work: false, reason: 'charging_up' };
  return { work: true, reason: 'ready' };
}

/** Rest when cases get much slower than the best this phone did for the same model. */
export class HeatWatch {
  constructor() { this.model = null; this.best = 0; this.samples = 0; this.slow = 0; }

  /** Returns true when the phone should rest now. */
  record(model, tokensPerSecond) {
    if (!(tokensPerSecond > 0)) return false;
    if (model !== this.model) { this.model = model; this.best = 0; this.samples = 0; this.slow = 0; }
    this.samples += 1;
    if (this.samples <= 3 || tokensPerSecond > this.best) {
      this.best = Math.max(this.best, tokensPerSecond);
      if (this.samples <= 3) return false;
    }
    if (tokensPerSecond < SLOWDOWN * this.best) {
      this.slow += 1;
      if (this.slow >= SLOW_CASES) { this.slow = 0; return true; }
    } else {
      this.slow = 0;
    }
    return false;
  }
}

/** Notice a battery that falls while plugged in (a weak charger or a hot phone throttling its charging). */
export class DrainWatch {
  constructor() { this.peak = null; }

  reset() { this.peak = null; }

  /** Returns true when the battery has fallen DRAIN_POINTS below its peak while charging and working. */
  record(level, charging, working) {
    if (!charging || !working || typeof level !== 'number') { this.peak = null; return false; }
    this.peak = this.peak === null ? level : Math.max(this.peak, level);
    if (level <= this.peak - DRAIN_POINTS) { this.peak = null; return true; }
    return false;
  }
}

/** Decode speed of one case in tokens per second, or null when it is too short to say. */
export function caseSpeed(result) {
  const tokens = (result && result.tokens && result.tokens.length) || 0;
  if (tokens < 4 || !(result.answerSeconds > 0)) return null;
  return tokens / result.answerSeconds;
}
