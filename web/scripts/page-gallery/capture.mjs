#!/usr/bin/env node
// Render every page of the web app (scripts/page-gallery/catalog.mjs) from Storybook's demo workspace:
// desktop light, desktop dark and phone, saved as WebP with a gallery page that shows them grouped by area.
//
// Usage: npm run page-gallery -- [--start] [--port 6006] [--out .screenshots/page-gallery] [--only <regex on page key>]
//        [--stories ../docs/product/user-stories.md] [--chromium /path/to/chrome]
// Output: <out>/index.html, <out>/pages.js, <out>/pages.json and <out>/img/<page>-<light|dark|phone>.webp.
import { chromium } from 'playwright';
import { spawn, execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { areas } from './catalog.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const arg = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i === -1 ? fallback : process.argv[i + 1]; };
const flag = (name) => process.argv.includes(`--${name}`);
const port = Number(arg('port', '6006'));
const origin = `http://127.0.0.1:${port}`;
const out = resolve(arg('out', '.screenshots/page-gallery'));
const only = new RegExp(arg('only', '.'));
const storiesFile = resolve(arg('stories', join(here, '../../../docs/product/user-stories.md')));
const executablePath = arg('chromium', process.env.CHROMIUM_PATH || (existsSync('/opt/pw-browsers/chromium') ? '/opt/pw-browsers/chromium' : undefined));

const VARIANTS = [
  { id: 'light', label: 'Light', viewport: { width: 1440, height: 900 }, scale: 1, theme: 'light', maxHeight: 2600, maxWidth: 1400 },
  { id: 'dark', label: 'Dark', viewport: { width: 1440, height: 900 }, scale: 1, theme: 'dark', maxHeight: 2600, maxWidth: 1400 },
  { id: 'phone', label: 'Phone', viewport: { width: 390, height: 844 }, scale: 2, theme: 'light', maxHeight: 3400, maxWidth: 440, mobile: true },
];

/** Story IDs from the user stories doc, keyed by the first hash route on each story's "Where:" line. */
function userStories() {
  if (!existsSync(storiesFile)) return {};
  const byRoute = {};
  let current = null;
  for (const line of readFileSync(storiesFile, 'utf8').split('\n')) {
    const heading = line.match(/^###\s+([A-Z]{2,3}-\d+)\s+(.*)$/);
    if (heading) { current = { id: heading[1], title: heading[2].trim() }; continue; }
    const where = current && line.match(/^-\s*Where:.*?`(#[a-z-]+)/);
    if (where) { (byRoute[where[1]] ??= []).push(current); current = null; }
  }
  return byRoute;
}

let server;
if (flag('start')) {
  server = spawn('npx', ['storybook', 'dev', '--host', '127.0.0.1', '-p', String(port), '--ci', '--no-open'], { stdio: 'ignore' });
  process.on('exit', () => server?.kill());
}
for (let attempt = 0; ; attempt += 1) {
  try { if ((await fetch(`${origin}/index.json`)).ok) break; } catch { /* not ready */ }
  if (attempt > 180) throw new Error(`Storybook did not answer on ${origin}`);
  await new Promise((done) => setTimeout(done, 1000));
}

const git = (...args) => { try { return execFileSync('git', args, { encoding: 'utf8' }).trim(); } catch { return ''; } };
const meta = { commit: git('rev-parse', 'HEAD'), commitDate: git('log', '-1', '--format=%cI'), subject: git('log', '-1', '--format=%s'), capturedAt: new Date().toISOString() };
const stories = userStories();
mkdirSync(join(out, 'img'), { recursive: true });

const browser = await chromium.launch({ executablePath });
const converter = await (await browser.newContext()).newPage();

/** PNG -> WebP (quality 0.72), scaled down to maxWidth, using the browser's own encoder. */
async function toWebp(png, maxWidth) {
  return converter.evaluate(async ({ data, maxWidth }) => {
    const image = new Image();
    image.src = `data:image/png;base64,${data}`;
    await image.decode();
    const ratio = Math.min(1, maxWidth / image.naturalWidth);
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(image.naturalWidth * ratio);
    canvas.height = Math.round(image.naturalHeight * ratio);
    const context = canvas.getContext('2d');
    context.imageSmoothingQuality = 'high';
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    return { url: canvas.toDataURL('image/webp', 0.72), width: canvas.width, height: canvas.height };
  }, { data: png.toString('base64'), maxWidth });
}

async function open(page, entry, theme) {
  const story = entry.story ?? 'modelanvil-screens--overview';
  for (let attempt = 0; ; attempt += 1) {
    try { await page.goto(`${origin}/iframe.html?id=${story}&viewMode=story`, { waitUntil: 'load', timeout: 60000 }); break; }
    catch (error) { if (attempt >= 2) throw error; await page.waitForTimeout(1500); }
  }
  // A story's play function marks the root once its checks pass; stories that click through a flow need it to finish.
  // Other pages are ready once the page heading is up and nothing is loading.
  const verified = await page.waitForSelector('#storybook-root[data-demo-verified="passed"]', { timeout: entry.play ? 30000 : 4000 }).then(() => true, () => false);
  await page.waitForFunction(() => document.querySelector('#storybook-root h1') && !document.body.innerText.includes('Loading workspace data…'), null, { timeout: 15000 }).catch(() => undefined);
  if (entry.hash) {
    await page.evaluate((hash) => { window.location.hash = hash; }, entry.hash);
    await page.waitForTimeout(800);
  }
  await page.evaluate((value) => { document.documentElement.dataset.theme = value; try { localStorage.setItem('modelanvil_theme', value); } catch { /* storage unavailable */ } }, theme);
  for (const step of entry.steps ?? []) {
    await page.getByRole(step.role, { name: step.name }).first().click({ timeout: 10000 });
    await page.waitForTimeout(900);
  }
  await page.waitForTimeout(entry.hash || entry.steps ? 2000 : 1200);
  return verified;
}

const results = [];
for (const variant of VARIANTS) {
  const context = await browser.newContext({ viewport: variant.viewport, deviceScaleFactor: variant.scale, isMobile: !!variant.mobile, hasTouch: !!variant.mobile, colorScheme: variant.theme, reducedMotion: 'reduce' });
  await context.addInitScript((value) => { try { localStorage.setItem('modelanvil_theme', value); } catch { /* storage unavailable */ } }, variant.theme);
  // The demo banner and live hardware readings change between runs; leave them out of the gallery.
  await context.addInitScript(() => {
    const style = () => { const node = document.createElement('style'); node.textContent = '.storybook-demo-banner{display:none!important}'; document.head.append(node); };
    if (document.head) style(); else document.addEventListener('DOMContentLoaded', style);
  });
  const page = await context.newPage();
  let problems = [];
  let missed = [];
  page.on('console', (message) => { const text = message.text(); if (text.startsWith('Unmocked demo request')) problems.push(text.replace('Unmocked demo request: ', 'no demo data: ')); });
  // API calls answered by Storybook's own server instead of the demo network's service worker (it was not in control yet,
  // or the browser had restarted it). The page then shows sign-in or HTTP errors that are not in the app, so open it again.
  page.on('response', (response) => {
    const path = new URL(response.url()).pathname;
    if (path.startsWith('/api/') && !response.fromServiceWorker()) missed.push(`missed the demo network: ${response.request().method()} ${path} (HTTP ${response.status()})`);
  });
  for (const { area, pages } of areas) {
    for (const entry of pages) {
      if (!only.test(entry.key)) continue;
      const file = `img/${entry.key}-${variant.id}.webp`;
      try {
        let verified = false;
        for (let attempt = 0; ; attempt += 1) {
          problems = [];
          missed = [];
          verified = await open(page, entry, variant.theme);
          if (!missed.length || attempt >= 2) break;
          console.log(`retry   ${entry.key} ${variant.id}: ${missed[0]}`);
        }
        problems.push(...missed);
        const alerts = (await page.locator('[role=alert]:visible').allInnerTexts()).map((text) => text.trim()).filter(Boolean);
        const fullHeight = entry.dialog ? variant.viewport.height : await page.evaluate(() => document.documentElement.scrollHeight);
        const height = Math.min(fullHeight, variant.maxHeight);
        // Grow the viewport to the page instead of a full-page shot, so the fixed nav rail and header span the whole picture.
        if (height > variant.viewport.height) { await page.setViewportSize({ width: variant.viewport.width, height }); await page.waitForTimeout(500); }
        const png = await page.screenshot({ animations: 'disabled' });
        await page.setViewportSize(variant.viewport);
        const webp = await toWebp(png, variant.maxWidth);
        writeFileSync(join(out, file), Buffer.from(webp.url.split(',')[1], 'base64'));
        let row = results.find((item) => item.key === entry.key);
        if (!row) {
          row = { area, key: entry.key, name: entry.name, route: entry.route ?? entry.hash, stories: stories[(entry.route ?? entry.hash ?? '').split(/[/?]/)[0]] ?? [], shots: {}, notes: [] };
          results.push(row);
        }
        row.shots[variant.id] = [file, webp.width, webp.height, fullHeight > height];
        for (const note of [...new Set([...problems, ...alerts.map((text) => `alert: ${text.slice(0, 160)}`)])]) if (!row.notes.includes(note)) row.notes.push(note);
        console.log(`${verified ? 'checked' : 'ok     '} ${entry.key} ${variant.id}${problems.length + alerts.length ? ` (${problems.length + alerts.length} notes)` : ''}`);
      } catch (error) {
        console.log(`FAILED  ${entry.key} ${variant.id}: ${String(error.message).split('\n')[0]}`);
      }
    }
  }
  await context.close();
}
await browser.close();
server?.kill();

const order = areas.flatMap(({ pages }) => pages.map((entry) => entry.key));
results.sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
const data = { meta, variants: VARIANTS.map(({ id, label }) => ({ id, label })), areas: areas.map(({ area }) => area), pages: results };
writeFileSync(join(out, 'pages.json'), `${JSON.stringify(data, null, 1)}\n`);
writeFileSync(join(out, 'pages.js'), `window.PAGE_GALLERY = ${JSON.stringify(data)};\n`);
copyFileSync(join(here, 'index.html'), join(out, 'index.html'));
const notes = results.filter((row) => row.notes.length);
console.log(`${results.length} pages, ${results.reduce((sum, row) => sum + Object.keys(row.shots).length, 0)} screenshots in ${out}`);
if (notes.length) console.log(`pages with notes: ${notes.map((row) => row.key).join(', ')}`);
