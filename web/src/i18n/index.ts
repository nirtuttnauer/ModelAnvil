/**
 * Minimal, dependency-free translations.
 *
 * - English (messages/en.ts) is the source catalog and defines every key.
 * - Other catalogs are typed against it, so `tsc` fails when a key is missing.
 * - `t(key, values)` fills `{name}` placeholders; `tp(key, count)` picks `.one`/`.other`
 *   (and `.two`/`.few`/`.many` where the language has them) with Intl.PluralRules.
 * - The chosen language is saved in localStorage and sets <html lang dir>.
 */
import { useSyncExternalStore } from 'react';
import { en, type MessageKey } from './messages/en.ts';
import { he } from './messages/he.ts';
import { es } from './messages/es.ts';
import { de } from './messages/de.ts';

export type { MessageKey };
export type Locale = 'en' | 'he' | 'es' | 'de';

export const LOCALES: { code: Locale; name: string; dir: 'ltr' | 'rtl' }[] = [
  { code: 'en', name: 'English', dir: 'ltr' },
  { code: 'es', name: 'Español', dir: 'ltr' },
  { code: 'de', name: 'Deutsch', dir: 'ltr' },
  { code: 'he', name: 'עברית', dir: 'rtl' },
];

const catalogs: Record<Locale, Partial<Record<string, string>>> = { en, he, es, de };
const STORAGE_KEY = 'modelanvil_locale';

export function isLocale(value: unknown): value is Locale {
  return typeof value === 'string' && LOCALES.some(locale => locale.code === value);
}

/** Saved choice first, then the browser's languages, then English. */
export function detectLocale(saved: string | null, preferred: readonly string[]): Locale {
  if (isLocale(saved)) return saved;
  for (const tag of preferred) {
    const base = tag.toLowerCase().split('-')[0];
    // "iw" is the legacy code some systems still report for Hebrew.
    const code = base === 'iw' ? 'he' : base;
    if (isLocale(code)) return code;
  }
  return 'en';
}

function initialLocale(): Locale {
  let saved: string | null = null;
  try { saved = globalThis.localStorage?.getItem(STORAGE_KEY) ?? null; } catch { /* storage blocked */ }
  // Outside a browser (node tests, server rendering) stay on English rather than the machine's locale.
  const browser = typeof document === 'undefined' ? undefined : globalThis.navigator;
  return detectLocale(saved, browser?.languages?.length ? browser.languages : [browser?.language || 'en']);
}

let current: Locale = initialLocale();
const listeners = new Set<() => void>();

export function getLocale(): Locale { return current; }
export function localeDirection(locale: Locale = current): 'ltr' | 'rtl' {
  return LOCALES.find(item => item.code === locale)?.dir ?? 'ltr';
}

/** Apply <html lang> and <html dir>. Call once before first paint and on every change. */
export function applyLocale(locale: Locale = current) {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = locale;
  document.documentElement.dir = localeDirection(locale);
}

export function setLocale(locale: Locale) {
  if (locale === current) return;
  current = locale;
  try { localStorage.setItem(STORAGE_KEY, locale); } catch { /* storage blocked */ }
  applyLocale(locale);
  listeners.forEach(listener => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

/** Re-render when the language changes. Use in any component that calls t() during render. */
export function useLocale(): Locale {
  return useSyncExternalStore(subscribe, getLocale, () => 'en');
}

export type MessageValues = Record<string, string | number>;

export function format(template: string, values?: MessageValues, locale: Locale = current): string {
  if (!values) return template;
  return template.replace(/\{(\w+)\}/g, (match, name: string) => {
    const value = values[name];
    if (value === undefined) return match;
    return typeof value === 'number' ? value.toLocaleString(locale) : value;
  });
}

export function translate(locale: Locale, key: MessageKey, values?: MessageValues): string {
  return format(catalogs[locale][key] ?? en[key], values, locale);
}

export function t(key: MessageKey, values?: MessageValues): string {
  return translate(current, key, values);
}

/** Plural message: looks up `${key}.${category}`, falling back to `.other`. `{count}` is filled in. */
export function tp(key: string, count: number, values?: MessageValues): string {
  const category = new Intl.PluralRules(current).select(count);
  const catalog = catalogs[current];
  const template = catalog[`${key}.${category}`] ?? catalog[`${key}.other`]
    ?? (en as Record<string, string>)[`${key}.${new Intl.PluralRules('en').select(count)}`] ?? (en as Record<string, string>)[`${key}.other`] ?? key;
  return format(template, { count, ...values });
}
