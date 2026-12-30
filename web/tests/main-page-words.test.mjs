import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { en } from '../src/i18n/messages/en.ts';
import { he } from '../src/i18n/messages/he.ts';
import { es } from '../src/i18n/messages/es.ts';
import { de } from '../src/i18n/messages/de.ts';

// The word list is in docs/engineering/frontend-workspace.md, "One word for each idea".
const src = resolve(dirname(fileURLToPath(import.meta.url)), '../src');
const MAIN_PAGES = ['OverviewPage', 'ModelsPage', 'BuiltModelPage', 'GetStartedPage', 'ChatPage', 'DatasetsPage', 'InboxPage', 'LabelPage'];

const AVOID = {
  en: /\b(pools?|tokenizers?|budgets?|suites?|specs?|deploy\w*|serv(?:es|ing|ed)|candidates?|datasets?|evaluat\w*|fine-?tun\w*|checkpoints?|endpoints?|inference|epochs?|regist(?:ry|er|ered)|releases?|(?:training|tool|open|this|the|a|latest|finished|interrupted) runs?)\b/i,
  he: /מאגרי? (?:ה)?עובדים|טוקנייזר|תקציב|פריס[הות]|פרוס|פרסו(?!ם|מ)|פורס(?!ם|מ)|נפרס|מועמד|מערכ?י? ה?נתונים|מ?הערכה|הערכות|כוונ(?:ון|נו)|[הר]רצת ה?אימון|ריצת ה?אימון|הסקה/,
  es: /grupos? de workers|tokenizador|presupuesto|desp(?:lieg|legad)|candidat|conjuntos? de datos|evalua|ajuste fino|inferencia|ejecuci(?:ón|ones) de entrenamiento/i,
  de: /\bPools?\b|-Pool|Tokenizer|Budget|bereit(?:stell|gestellt|zustellen)|Bereitstellung|Kandidat|Datens[aä]tz|Evaluier|Fein(?:abstimm|tun)|Fine-Tuning|Inferenz|Trainingsl[aä]uf|Checkpoint/i,
};

/** Parts that show on a main page only after someone turned Advanced tools or an experiment on. */
const ADVANCED = {
  'components/overview/OnboardingChecklist.tsx': 'the setup checklist for the Advanced pages, shown on Home with Advanced tools on',
  'components/models/ManualRegistration.tsx': 'adding a model by hand, shown on Models with Advanced tools on',
  'components/models/PrerequisiteModals.tsx': 'opened on Models only from the form for adding a model by hand, with Advanced tools on',
  'components/models/OrganizationModels.tsx': 'the shared model exchange, an experiment that is off by default',
};
/** Single texts that keep an avoided word, each with its reason. */
const ALLOWED = {
  'steps.title.deploy': 'the English that finished builds have stored; it is how the translation is found',
  'steps.note.serving': 'the English that finished builds have stored; it is how the translation is found',
  'steps.note.servingChosen': 'the English that finished builds have stored; it is how the translation is found',
  'train.method.full': 'the name of a training method, shown for a training started on the Advanced Fine-tune page',
  'models.tokenizerRegistered': 'confirms an action that only the Advanced form on Models offers',
  'nav.budgets': 'the name of an Advanced page, linked on Home only with Advanced tools on',
  'overview.policies.one': 'the usage line on Home, shown only with Advanced tools on',
  'overview.policies.other': 'the usage line on Home, shown only with Advanced tools on',
  'tchat.pool': 'under Technical details of the Playground tools, with the first one already chosen',
  'tchat.allowedAfter': 'names the address of an installed tool server, which has no everyday word',
  'tchat.promptHint': 'a false match in Hebrew: the word means "estimate" here, not a test of a model',
  'hubdata.placeholder': 'the web address of examples on Hugging Face, which contains the word',
};
/** Files whose own English keeps an avoided word, each with its reason. */
const WRITTEN = {
  'components/shared/Charts.tsx': 'the chart of the Advanced Evaluate page, in a file that Home shares',
  'components/shared/DataInspector.tsx': 'the result view of the Advanced Evaluate page, in a file that Data shares',
  'pages/DatasetsPage.tsx': 'a style name and not a text',
};
/** Files on a main page that keep a sentence in English for everyone, each with its reason. */
const ENGLISH = {
  'components/access/TeamAccess.tsx': 'the three sentences the server answers with, used to find their translations',
  'components/delight/Celebration.tsx': 'the finish of a training started on the Advanced Fine-tune page, in a file that Home shares',
  'components/shared/Charts.tsx': 'the chart of the Advanced Evaluate page, in a file that Home shares',
  'components/shared/DataInspector.tsx': 'the result view of the Advanced Evaluate page, in a file that Data shares',
  'components/training/StarterModelSetup.tsx': 'a command to type in a terminal',
  'pages/DatasetsPage.tsx': 'an example row and the name of an error, neither of which is a text on the page',
  'pages/ToolsChat.tsx': 'the example question, which is sent to the model as written',
};

function sources() {
  const seen = new Set(), skipped = new Set();
  const visit = file => {
    const name = relative(src, file);
    if (seen.has(file) || name.startsWith('i18n')) return;
    if (name in ADVANCED) { skipped.add(name); return; }
    seen.add(file);
    const code = readFileSync(file, 'utf8').replace(/import type [^;]*;/g, '');
    for (const [, target] of code.matchAll(/(?:from|import\()\s*['"](\.[^'"]+)['"]/g)) {
      const base = resolve(dirname(file), target);
      const found = [base, `${base}.tsx`, `${base}.ts`, `${base}/index.ts`, `${base}/index.tsx`].find(path => /\.tsx?$/.test(path) && existsSync(path) && statSync(path).isFile());
      if (found) visit(found);
    }
  };
  MAIN_PAGES.forEach(page => visit(resolve(src, `pages/${page}.tsx`)));
  return { files: [...seen], skipped };
}

/** Message keys a file names, also those built from a prefix such as `build.status.${status}`. */
function keysIn(file) {
  const found = new Set();
  for (const [, text] of readFileSync(file, 'utf8').matchAll(/['"`]([a-zA-Z][\w-]*\.[^'"`\s]+)['"`]/g)) {
    if (text.includes('${')) {
      const prefix = text.slice(0, text.indexOf('${'));
      if (prefix.includes('.')) Object.keys(en).filter(key => key.startsWith(prefix)).forEach(key => found.add(key));
    } else for (const key of [text, `${text}.one`, `${text}.other`]) if (key in en) found.add(key);
  }
  return found;
}

/** English written straight into a component: quoted sentences and the text between tags. */
function wordsIn(file) {
  const code = readFileSync(file, 'utf8').replace(/\/\*[\s\S]*?\*\/|(?<=^|\s)\/\/.*$/gm, '');
  return [...code.matchAll(/'([^'\n]*)'|"([^"\n]*)"|`([^`]*)`|>([^<>{}\n]+)</g)].map(match => (match[1] ?? match[2] ?? match[3] ?? match[4]).replace(/\$\{[^}]*\}/g, ''))
    .filter(text => /[A-Za-z]{2,} [a-z]{2,}/.test(text) && !/=>|className/.test(text));
}

const { files, skipped } = sources();

test('the main pages use the words on the list in all four languages', () => {
  const problems = [], used = new Set();
  for (const file of files) for (const key of keysIn(file)) for (const [language, messages] of Object.entries({ en, he, es, de })) {
    const word = messages[key].replace(/\{\w+\}/g, '').match(AVOID[language])?.[0];
    if (!word) continue;
    if (key in ALLOWED) used.add(key);
    else problems.push(`${relative(src, file)}: ${key} (${language}) says "${word}"`);
  }
  assert.deepEqual([...new Set(problems)], [], 'Use the word list in docs/engineering/frontend-workspace.md, or give the reason in ALLOWED.');
  assert.deepEqual(Object.keys(ALLOWED).filter(key => !used.has(key)), [], 'These texts no longer need an exception.');
});

test('English written straight into a main page uses the same words', () => {
  const problems = [], used = new Set();
  for (const file of files.filter(name => name.endsWith('.tsx'))) for (const text of wordsIn(file)) {
    const name = relative(src, file), word = text.match(AVOID.en)?.[0];
    if (!word) continue;
    if (name in WRITTEN) used.add(name);
    else problems.push(`${name} says "${word}" in "${text.slice(0, 90)}"`);
  }
  assert.deepEqual([...new Set(problems)], []);
  assert.deepEqual(Object.keys(WRITTEN).filter(name => !used.has(name)), [], 'These files no longer need an exception.');
});

test('a main page has no sentence written only in English', () => {
  const problems = [], used = new Set();
  for (const file of files.filter(name => name.endsWith('.tsx'))) for (const text of wordsIn(file)) {
    const name = relative(src, file);
    if (!/^\s*[A-Z]/.test(text)) continue;
    if (name in ENGLISH) used.add(name);
    else problems.push(`${name} says "${text.trim().slice(0, 90)}"`);
  }
  assert.deepEqual([...new Set(problems)], [], 'Put the text in web/src/i18n/messages/areas in all four languages, or give the reason in ENGLISH.');
  assert.deepEqual(Object.keys(ENGLISH).filter(name => !used.has(name)), [], 'These files no longer need an exception.');
});

test('every part left out of the word check still exists and says why', () => {
  assert.deepEqual(Object.keys(ADVANCED).filter(name => !skipped.has(name)), []);
  for (const reason of [...Object.values(ADVANCED), ...Object.values(ALLOWED), ...Object.values(WRITTEN), ...Object.values(ENGLISH)]) assert.ok(reason.length > 20);
});

test('the Inbox has one name in each language', () => {
  const others = [[en, /(failure|mistakes?|error) inbox|\binbox\b/], [he, /(?<!כ)תיבת ה(?!טעויות)|[להמב]תיבה(?![\u05d0-\u05ea])/], [es, /\bbandeja\b|Bandeja de (errores|fallos)/], [de, /Fehler-?eingang/i]];
  for (const [catalog, other] of others) for (const [key, text] of Object.entries(catalog)) assert.doesNotMatch(text, other, `${key} gives the Inbox another name`);
});
