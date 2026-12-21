import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

// Page and component stylesheets hold layout only. Everything that styles an element or a primitive
// lives in src/design-system (tokens → semantic → base → primitives) or in src/app.css (shell).
const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const stripComments = (css) => css.replace(/\/\*[\s\S]*?\*\//g, '');
const selectors = (css) => [...stripComments(css).matchAll(/(?:^|[{};])\s*([^{};]+?)\s*\{/g)].map(match => match[1]).filter(selector => !selector.startsWith('@'));

const pages = readdirSync(new URL('../src/pages/styles/', import.meta.url))
  .filter(name => name.endsWith('.css'))
  .map(name => [`../src/pages/styles/${name}`, read(`../src/pages/styles/${name}`)]);
const components = readdirSync(new URL('../src/components/', import.meta.url), { recursive: true })
  .filter(name => name.endsWith('.css'))
  .map(name => [`../src/components/${name}`, read(`../src/components/${name}`)]);
const legacy = /\.(panel|panel-title|panel-body|notice|state|badge|form-grid|detail-box|workspace-details|text-button|icon-button|resource-table|empty-state)(?![\w-])/;

test('page stylesheets declare the layer order and wrap their rules in the pages layer', () => {
  assert.ok(pages.length > 0);
  for (const [name, css] of pages) {
    assert.match(css, /^@layer tokens, base, primitives, shell, pages;/, `${name} must start with the layer order`);
    assert.match(css, /@layer pages \{/, `${name} must wrap its rules in @layer pages`);
  }
});

test('page stylesheets contain layout only: no element, primitive or legacy selectors, no overrides, no color literals', () => {
  for (const [name, css] of pages) {
    assert.doesNotMatch(css, /\[data-ui/, `${name} restyles a primitive`);
    assert.doesNotMatch(css, /!important/, `${name} uses !important`);
    assert.doesNotMatch(stripComments(css), /#[0-9a-fA-F]{3,8}\b/, `${name} contains a color literal`);
    assert.doesNotMatch(css, legacy, `${name} references a retired class`);
    for (const selector of selectors(css)) for (const part of selector.split(',')) {
      assert.doesNotMatch(part.trim(), /^[a-z][a-z0-9]*(?![\w-])/, `${name}: "${part.trim()}" styles an element outside a class scope`);
    }
  }
});

test('component stylesheets stay free of overrides, color literals and retired classes', () => {
  for (const [name, css] of components) {
    assert.doesNotMatch(css, /!important/, `${name} uses !important`);
    assert.doesNotMatch(stripComments(css), /#[0-9a-fA-F]{3,8}\b/, `${name} contains a color literal`);
    assert.doesNotMatch(css, legacy, `${name} references a retired class`);
  }
});

test('the shell imports only the design system and its own stylesheet', () => {
  const main = read('../src/main.tsx');
  assert.match(main, /import '\.\/design-system\/index\.css';/);
  assert.match(main, /import '\.\/app\.css';/);
  for (const retired of ['style.css', 'premium.css', 'workspace-ui.css', 'design-system/components.css']) {
    assert.ok(!main.includes(retired), `main.tsx still imports ${retired}`);
  }
  assert.doesNotMatch(read('../src/design-system/primitives.css'), /LEGACY ALIASES/, 'the legacy alias block must stay deleted');
});

test('every stylesheet uses logical properties, so Hebrew and other right-to-left layouts mirror correctly', () => {
  const root = new URL('../src/', import.meta.url);
  const physical = /(?:^|[\s;{])(?:left|right)\s*:|(?:margin|padding|border)-(?:left|right)\b|text-align\s*:\s*(?:left|right)\b|float\s*:\s*(?:left|right)\b/;
  // Decorative embers are placed at random horizontal positions; their direction carries no meaning.
  const allowed = new Set(['components/delight/delight.css']);
  const offenders = readdirSync(root, { recursive: true })
    .filter(name => name.endsWith('.css') && !allowed.has(name.replaceAll('\\', '/')))
    .flatMap(name => stripComments(readFileSync(new URL(name, root), 'utf8')).split('\n')
      .filter(line => physical.test(line)).map(line => `${name}: ${line.trim().slice(0, 100)}`));
  assert.deepEqual(offenders, []);
});

test('sizes come from the design scales: no raw font sizes, radii or stacking numbers outside the design system', () => {
  const root = new URL('../src/', import.meta.url);
  const definitions = new Set(['design-system/tokens.css', 'design-system/semantic.css']);
  const offenders = [];
  for (const name of readdirSync(root, { recursive: true })) {
    const path = name.replaceAll('\\', '/');
    if (!path.endsWith('.css') || definitions.has(path) || path.startsWith('stories/')) continue;
    for (const rule of stripComments(readFileSync(new URL(name, root), 'utf8')).matchAll(/([^{}]*)\{([^{}]*)\}/g)) {
      const [selector, body] = [rule[1].trim(), rule[2]];
      // SVG text is sized in the chart's own user units, so it keeps a number.
      const svgText = /(^|[\s>,])text$/.test(selector.split(',').at(-1).trim());
      for (const [, value] of body.matchAll(/font-size:\s*([^;]+)/g)) if (/\d+px/.test(value) && !/max\(|clamp\(/.test(value) && !svgText) offenders.push(`${path}: font-size ${value.trim()} (use --type-*)`);
      for (const [, value] of body.matchAll(/border-(?:[a-z-]+-)?radius:\s*([^;]+)/g)) if (/\b[1-9]\d*px/.test(value)) offenders.push(`${path}: radius ${value.trim()} (use --radius-xs|sm|control|panel|lg|overlay|pill)`);
      for (const [, value] of body.matchAll(/z-index:\s*([^;]+)/g)) if (/^\d+$/.test(value.trim()) && Number(value) > 2) offenders.push(`${path}: z-index ${value.trim()} (use --z-*)`);
    }
  }
  assert.deepEqual(offenders, []);
});

// Accent colour means "the main action" or "what is selected, current or in progress" (plus chart series and
// the opt-in fun layer). A decorative icon tile, heading glyph or callout border stays neutral, so the one
// accent on a screen is always the thing to press or the thing you picked.
const ACCENT = /var\(--(?:primary|primary-surface|primary-border|primary-gradient|primary-shadow|primary-pressed|primary-text|on-primary)\)/;
const ACCENT_STATES = [
  /:hover|:focus|:active|:checked|\[open\]|::selection|^\d+%|^from$|^to$/, // interaction states and keyframes
  /aria-(?:selected|current|pressed|checked|expanded)|data-(?:selected|active|current|state|next|phase)|selected|active|current|next|check/i, // selection and the current step
  /primary|\ba\b|\ba:|link/i, // the main action and links
  /progress|running|live|spinner|drag|drop|caret|range|slider|thumb/i, // work in progress and direct manipulation
  /chart|bar\b|bar[ >\][]|meter|graph|dot|regions|activity|rank|leader|trained|learned|candidate|data-human|data-write|chat-user|data-role="user"|data-connected/i, // data series: your model, your message, the leader
  /celebrat|fun|milestone|finish|embers/i, // the opt-in fun layer
];
test('accent colour is kept for the main action and for selection, never decoration', () => {
  const offenders = [];
  for (const [name, css] of [...pages, ...components]) {
    for (const [, selector, body] of stripComments(css).matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      const sel = selector.trim();
      if (ACCENT_STATES.some(pattern => pattern.test(sel))) continue;
      for (const declaration of body.split(';')) {
        if (ACCENT.test(declaration) && !/^\s*accent-color\s*:/.test(declaration)) offenders.push(`${name}: ${sel} { ${declaration.trim()} }`);
      }
    }
  }
  assert.deepEqual(offenders, [], 'use a neutral token (--surface-subtle, --border, --text-secondary) for decoration');
});

// Motion has named roles in semantic.css (--duration-fast/-/slow/reveal/spin/pulse/celebrate, --ease-out/in-out/linear).
// A raw time or easing in a transition or animation would drift from them; 1ms is kept for reduced-motion resets.
test('motion uses the named duration and easing roles', () => {
  const sheets = [...pages, ...components, ['../src/app.css', read('../src/app.css')], ['../src/design-system/base.css', read('../src/design-system/base.css')], ['../src/design-system/primitives.css', read('../src/design-system/primitives.css')]];
  const offenders = [];
  for (const [name, css] of sheets) {
    for (const [, declaration] of stripComments(css).matchAll(/((?:transition|animation)(?:-[a-z-]+)?\s*:[^;}]+)/g)) {
      const raw = declaration.replace(/var\([^)]*\)/g, '');
      if (/(?<![\w.-])(?!1ms\b)\d*\.?\d+m?s\b|(?<![\w-])(?:ease|ease-in|ease-out|ease-in-out|linear)(?![\w-])|cubic-bezier|steps\(/.test(raw)) offenders.push(`${name}: ${declaration.trim()}`);
    }
  }
  assert.deepEqual(offenders, [], 'use --duration-* and --ease-* from semantic.css');
});
