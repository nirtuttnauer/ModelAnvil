// The browser half of scripts/phone_browser_check.py: a phone (Chromium with phone emulation) opens the
// phone page, pairs by the code in the link, and works while its fake battery says "charging".
// After its first finished case the charger is "unplugged": the page must stop and hand its case back.
// Then it is plugged in again so the evaluation can finish.
//
// usage: node scripts/phone_browser_check.mjs <https://host:port/> <code> <signal dir> <screens dir> <cases>
// Writes <signal dir>/unplug.json {stopped, returned, resumed} and exits 0 when all three held.
import { createRequire } from 'node:module';
import { existsSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');

const [url, code, signals, screens, casesArg] = process.argv.slice(2);
if (!url || !code || !signals || !screens) {
  console.error('usage: node scripts/phone_browser_check.mjs <url> <code> <signal dir> <screens dir> <cases>');
  process.exit(2);
}
const cases = Number(casesArg || 1);
const log = (...parts) => console.log(new Date().toISOString().slice(11, 19), ...parts);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function until(what, test, seconds = 120) {
  const end = Date.now() + seconds * 1000;
  while (Date.now() < end) {
    if (await test()) return true;
    await sleep(100);
  }
  throw new Error(`timed out waiting for: ${what}`);
}

// A battery the test can plug and unplug. Installed before the page's own scripts run.
const fakeBattery = () => {
  const battery = new EventTarget();
  battery.charging = true;
  battery.level = 0.8;
  battery.chargingTime = 0;
  battery.dischargingTime = Infinity;
  Object.defineProperty(navigator, 'getBattery', { value: () => Promise.resolve(battery), configurable: true });
  window.__plug = (on) => { battery.charging = on; battery.dispatchEvent(new Event('chargingchange')); };
};

const browser = await chromium.launch();
const result = { stopped: false, returned: false, resumed: false, results: 0, releases: 0, errors: [] };
let status = 1;
try {
  const context = await browser.newContext({ ...devices['Pixel 7'], ignoreHTTPSErrors: true, locale: 'en-US' });
  await context.addInitScript(fakeBattery);
  const page = await context.newPage();
  page.on('console', (message) => { if (message.type() === 'error') result.errors.push(message.text()); });
  page.on('pageerror', (error) => result.errors.push(String(error)));
  page.on('requestfinished', (request) => {
    const path = new URL(request.url()).pathname;
    if (/^\/v1\/work\/[^/]+\/result$/.test(path)) result.results += 1;
    if (/^\/v1\/work\/[^/]+\/release$/.test(path)) result.releases += 1;
  });
  const shot = (name) => page.screenshot({ path: join(screens, `${name}.png`) });
  const statusText = () => page.locator('h2.state').textContent({ timeout: 1000 }).catch(() => '');

  log('Opening', url);
  await page.goto(`${url}#code=${code}`);
  await page.locator('input[name=code]').waitFor();
  const filled = await page.locator('input[name=code]').inputValue();
  if (filled !== code) throw new Error(`the code from the link was not filled in (got ${JSON.stringify(filled)})`);
  await page.locator('input[name=name]').fill('Test phone');
  await shot('01-pair');
  await page.getByRole('button', { name: 'Pair' }).click();
  await page.locator('h2.state').waitFor({ timeout: 30000 });
  log('Paired; status:', await statusText());
  await shot('02-paired');

  // Cases on a tiny model take milliseconds, so the test steps in at fixed points instead of racing the page:
  // it photographs the page while the first answer is on its way back, and it unplugs the charger just as
  // the next case reaches the phone. The page must then hand that case back rather than run it.
  let unplugAt = null;
  await page.route('**/v1/work/*/result', async (route) => {
    if (result.results === 0) await shot('03-working');
    await route.continue();
  });
  await page.route('**/v1/work/next*', async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    if (cases > 1 && unplugAt === null && result.results >= 1 && body.trim() && body.trim() !== 'null') {
      unplugAt = result.results;
      log('A case is arriving after', unplugAt, 'finished case(s); unplugging now');
      await page.evaluate(() => window.__plug(false));
    }
    await route.fulfill({ response, body });
  });

  if (cases > 1) {
    await until('the charger unplugged with a case arriving', async () => unplugAt !== null, 600);
    await until('page says it waits for the charger', async () => /charger/i.test(await statusText()), 30);
    await until('the case handed back', async () => result.releases >= 1, 30).catch(() => {});
    result.returned = result.releases >= 1;
    await sleep(2000);
    result.stopped = result.results === unplugAt && /charger/i.test(await statusText());
    await shot('04-unplugged');
    log('Unplugged: stopped', result.stopped, 'returned', result.returned, `(${result.releases} release(s))`);
    log('Plugging back in');
    await page.evaluate(() => window.__plug(true));
  } else {
    result.stopped = result.returned = true; // nothing left to stop with one case
  }

  await until('evaluation done on the computer', async () => existsSync(join(signals, 'evaluation-done')), 1800);
  result.resumed = result.results >= cases;
  await sleep(500);
  await shot('05-done');
  await page.emulateMedia({ colorScheme: 'dark' });
  await shot('06-done-dark');
  await page.unrouteAll({ behavior: 'ignoreErrors' }); // the page's next long poll is still open
  log('Done:', JSON.stringify(result));
  status = result.stopped && result.returned && result.resumed && result.errors.length === 0 ? 0 : 1;
} catch (error) {
  result.errors.push(String(error && error.stack || error));
  console.error(error);
} finally {
  writeFileSync(join(signals, 'unplug.json'), JSON.stringify(result, null, 2));
  await browser.close();
}
process.exit(status);
