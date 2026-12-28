/** Whether the Advanced tools are in this person's menu: kept with their account, or in this browser when they came in with an API key. */
import { apiRequest } from './client.ts';

export interface Preferences { saved_in: 'account' | 'browser'; advanced_tools: boolean | null; used_advanced_tools: boolean | null }

const PATH = '/api/v1/accounts/preferences/';
const KEY = 'modelanvil_advanced_tools';

export const readPreferences = (token: string, signal?: AbortSignal) => apiRequest<Preferences>(PATH, token, { signal });

function inBrowser(): boolean | null {
  try { const value = localStorage.getItem(KEY); return value === 'on' ? true : value === 'off' ? false : null; } catch { return null; }
}

/**
 * The choice someone made, or the default for someone who never chose: shown when they already used an Advanced tool,
 * by the server's record or by the pages this browser remembers. `decided` says whether that answer is saved yet.
 */
export function startingChoice(preferences: Preferences, usedHere: boolean, browser: boolean | null): { on: boolean; decided: boolean } {
  const saved = preferences.saved_in === 'account' ? preferences.advanced_tools : browser;
  return saved === null ? { on: !!preferences.used_advanced_tools || usedHere, decided: false } : { on: saved, decided: true };
}

export async function saveChoice(token: string, savedIn: Preferences['saved_in'], on: boolean): Promise<void> {
  if (savedIn === 'account') { await apiRequest<Preferences>(PATH, token, { method: 'PATCH', body: JSON.stringify({ advanced_tools: on }) }); return; }
  try { localStorage.setItem(KEY, on ? 'on' : 'off'); } catch { /* storage blocked: the choice lasts until the page closes */ }
}

export async function loadChoice(token: string, usedHere: boolean, signal?: AbortSignal): Promise<{ on: boolean; savedIn: Preferences['saved_in'] }> {
  const preferences = await readPreferences(token, signal);
  const { on, decided } = startingChoice(preferences, usedHere, inBrowser());
  // Settle the default once, so it no longer moves with what this browser remembers.
  if (!decided && !signal?.aborted) await saveChoice(token, preferences.saved_in, on).catch(() => { /* asked again next time */ });
  return { on, savedIn: preferences.saved_in };
}
