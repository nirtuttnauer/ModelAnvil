import { useEffect, useState } from 'react';
import { t, useLocale, type MessageKey } from '../../i18n';
import { FUN_EVENT, FUN_KEY, SOUND_KEY, readFunPrefs, type FunPrefs } from '../../api/delight';

function read(): FunPrefs {
  try { return readFunPrefs(localStorage.getItem(FUN_KEY), localStorage.getItem(SOUND_KEY)); } catch { return readFunPrefs(null, null); }
}

/** Saves a fun-touches preference on this device and tells every open component. */
export function setFunPref(key: 'fun' | 'sounds', on: boolean) {
  try { localStorage.setItem(key === 'fun' ? FUN_KEY : SOUND_KEY, on ? 'on' : 'off'); } catch { /* storage blocked */ }
  applyFunAttribute();
  window.dispatchEvent(new Event(FUN_EVENT));
}

/** Mirrors the setting onto <html data-fun>, so stylesheets can switch every flourish off at once. */
export function applyFunAttribute() {
  document.documentElement.dataset.fun = read().fun ? 'on' : 'off';
}

export function useFun(): FunPrefs {
  const [prefs, setPrefs] = useState(read);
  useEffect(() => {
    const update = () => setPrefs(read());
    window.addEventListener(FUN_EVENT, update);
    window.addEventListener('storage', update);
    return () => { window.removeEventListener(FUN_EVENT, update); window.removeEventListener('storage', update); };
  }, []);
  return prefs;
}

export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

type FunEmptyKey = Extract<MessageKey, `fun.empty.${string}`>;

/** Picks a playful empty-state title while fun touches are on, and the plain one otherwise. The description stays plain either way. */
export function useFunTitle(): (plain: string, key: FunEmptyKey) => string {
  const { fun } = useFun();
  useLocale();
  return (plain, key) => (fun ? t(key) : plain);
}
