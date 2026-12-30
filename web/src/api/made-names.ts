import { getLocale, t } from '../i18n/index.ts';

/** Text that keeps its own direction inside the sentence around it (first-strong isolate). */
const isolated = (text: string) => `\u2068${text}\u2069`;

// The names a build gives to what it makes: fixed_tests.py and steps/train.py in modelanvil/builds.
const TEST = /^Blind test of ([\s\S]+?)(?: \(([0-9a-f]{12})\))?$/;
const EXAMPLES = /^([\s\S]+) \((training rows|teacher examples), build ([0-9a-f]{8}-[0-9a-f]{8})\)(?: (\d+))?$/;

/** The name of a test or of a collection of examples, in the reader's language when a build named it.
 *  A name that a person chose stays as written, and the stored name never changes. */
export function madeName(name: string): string {
  if (getLocale() === 'en') return name;
  const test = name.match(TEST);
  if (test) return t('built.name.test', { name: isolated(test[1]) }) + (test[2] ? ` (${isolated(test[2])})` : '');
  const examples = name.match(EXAMPLES);
  if (!examples) return name;
  const [, model, kind, build, again] = examples;
  return t(kind === 'training rows' ? 'built.name.rows' : 'built.name.teacher', { name: isolated(model), build: isolated(build) }) + (again ? ` ${again}` : '');
}
