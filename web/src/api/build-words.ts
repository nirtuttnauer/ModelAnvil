import type { ExampleCheck } from './build-examples.ts';
import { getLocale, t, type MessageKey } from '../i18n/index.ts';
import { madeName } from './made-names.ts';
import { steps } from '../i18n/messages/areas/steps.ts';

/** The rows a named place takes its words from, for a place that is itself a phrase the server writes. */
const PHRASES: Record<string, string> = { other: 'steps.other.', outcome: 'steps.outcome.', writer: 'steps.writer.', metric: 'steps.metric.' };
/** Places that hold a name or any other text. Every place not named here or in PHRASES holds a number. */
const TEXTS = new Set(['name', 'who', 'reason', 'language', 'names', 'into', ...Object.keys(PHRASES)]);

const rows = Object.entries(steps);
const rowsOf = (prefix: string) => rows.filter(([key]) => key.startsWith(prefix));

/** A row's English as the source of an expression. `group` opens a place: `(` keeps what it holds, `(?:` only finds it. */
function source(english: string, group: '(' | '(?:', places?: string[]): string {
  return english.split(/\{(\w+)\}/).map((part, index) => {
    // The server writes "1 row" and "2 rows"; one row here covers both.
    if (index % 2 === 0) return part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/^( \w+)s(?= )/, index ? '$1s?' : '$&');
    places?.push(part);
    if (Object.hasOwn(PHRASES, part)) return `${group}${rowsOf(PHRASES[part]).map(([, row]) => source(row[0], '(?:')).join('|')})`;
    if (part === 'names') return `${group}(?:(?!\\. )[\\s\\S])+?)`; // a list of labels never runs into the next sentence
    return `${group}${TEXTS.has(part) ? '[\\s\\S]+?' : '\\d+(?:[.,]\\d+)*|\\?'})`;
  }).join('');
}

/** `whole` finds a text that is only this sentence; `first` finds it at the start of a longer text. */
interface Pattern { key: MessageKey; places: string[]; whole: RegExp; first: RegExp }
function pattern([key, row]: (typeof rows)[number]): Pattern {
  const places: string[] = [], text = source(row[0], '(', places);
  return { key: key as MessageKey, places, whole: new RegExp(`^${text}$`, 'i'), first: new RegExp(`^${text}(?=\\s)`, 'i') };
}
const SENTENCES = ['title', 'note', 'warn', 'plan', 'check'].flatMap(part => rowsOf(`steps.${part}.`)).map(pattern);
const PHRASE_PATTERNS = new Map(Object.values(PHRASES).map(prefix => [prefix, rowsOf(prefix).map(pattern)]));

const LANGUAGE_CODES: Record<string, string> = {
  English: 'en', Hebrew: 'he', Arabic: 'ar', Spanish: 'es', German: 'de', French: 'fr', Italian: 'it', Portuguese: 'pt', Dutch: 'nl', Russian: 'ru',
  Ukrainian: 'uk', Polish: 'pl', Turkish: 'tr', Japanese: 'ja', Korean: 'ko', Chinese: 'zh', Hindi: 'hi', Greek: 'el', Swedish: 'sv',
};
/** A language the server names in English, in the reader's own language. A name typed by a person stays as typed.
 *  Spanish writes languages in lower case, except where one `starts` a sentence. */
export function languageName(english: string, starts = false): string {
  if (!Object.hasOwn(LANGUAGE_CODES, english)) return english;
  const name = new Intl.DisplayNames([getLocale()], { type: 'language' }).of(LANGUAGE_CODES[english]) ?? english;
  return starts ? name.charAt(0).toLocaleUpperCase(getLocale()) + name.slice(1) : name;
}

/** Text that keeps its own direction inside the sentence around it (first-strong isolate). */
const isolated = (text: string) => `\u2068${text}\u2069`;

/** "3.5" as the reader's language writes it. Whole numbers without a separator, and "?", stay as sent. */
function number(text: string): string {
  const found = text.match(/^\d{1,3}(?:,\d{3})+(\.\d+)?$|^\d+(\.\d+)$/);
  if (!found) return text;
  const digits = (found[1] ?? found[2] ?? '.').length - 1;
  return Number(text.replaceAll(',', '')).toLocaleString(getLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function fill({ key, places }: Pattern, found: RegExpMatchArray): string {
  const values: Record<string, string> = {};
  for (const [index, place] of places.entries()) {
    const text = found[index + 1];
    values[place] = Object.hasOwn(PHRASES, place) ? phrase(PHRASES[place], text) : place === 'language' ? languageName(text)
      : place === 'names' ? isolated(text.replace(/(\d+) more(?: rows?)?(?=\)|$)/g, (_, n: string) => t('steps.more', { n })))
      : place === 'name' ? isolated(madeName(text)) : TEXTS.has(place) ? isolated(text) : number(text);
  }
  return t(key, values);
}

function phrase(prefix: string, text: string): string {
  for (const item of PHRASE_PATTERNS.get(prefix) ?? []) {
    const found = text.match(item.whole);
    if (found) return fill(item, found);
  }
  return text;
}

/** Translates sentence by sentence. Null when any part of the text is not known, so a reader never gets half of it. */
function sentences(text: string): string | null {
  for (const item of SENTENCES) {
    const found = text.match(item.first), after = found && sentences(text.slice(found[0].length).trim());
    if (found && after) return `${fill(item, found)} ${after}`;
  }
  // Last, because a place that holds any text could otherwise swallow the sentences after it.
  for (const item of SENTENCES) {
    const whole = text.match(item.whole);
    if (whole) return fill(item, whole);
  }
  return null;
}

/** What the server wrote about a build, in the reader's language. Text it does not know, such as the reason of a failure, stays as sent. */
export function buildWords(text: string): string {
  if (!text || getLocale() === 'en') return text;
  return sentences(text.trim()) ?? isolated(text);
}

/** What a check of the person's examples found. Labels that look alike are named from the fields: a label can itself hold "and". */
export function checkWords(check: Pick<ExampleCheck, 'message' | 'code' | 'action'>): string {
  if (getLocale() === 'en' || check.code !== 'similar_labels' || check.action.kind !== 'merge') return buildWords(check.message);
  return `${t('steps.check.similar', { names: check.action.labels.map(isolated).join(', '), into: isolated(check.action.into) })} ${t('steps.check.joinSame')}`;
}
