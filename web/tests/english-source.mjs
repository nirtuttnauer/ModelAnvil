import { readFileSync } from 'node:fs';
import { en } from '../src/i18n/messages/en.ts';

/**
 * Read a source file with the English text written after every t('key') and tp('key') call,
 * so checks for user-facing phrases keep working after the strings moved to the catalogs.
 */
export function readEnglishSource(url) {
  return readFileSync(url, 'utf8').replace(/\bt(p?)\((['`])([\w.]+)\2/g, (call, plural, _quote, key) => {
    const text = plural ? [en[`${key}.one`], en[`${key}.other`]].filter(Boolean).join(' / ') : en[key] ?? '';
    return `${call} /* ${text} */`;
  });
}
