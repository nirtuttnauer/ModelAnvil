import { DEV_KEY, expect, test, type Page } from './fixtures';

// `vite preview` sends the rule of the real servers (vite.config.ts), so every other journey runs under it as well.

const HTML = '<h1 id="x">Waiting</h1><script>document.getElementById("x").textContent="The preview runs";'
  + 'try{localStorage.length;document.body.append(" with storage")}catch(e){document.body.append(" without storage")}'
  + 'fetch("/api/v1/health/").then(()=>document.body.append(" with network"),()=>document.body.append(" without network"))</script>';

async function call(page: Page, path: string, body: unknown, project?: string) {
  const answer = await page.request.fetch(path, { method: body ? 'POST' : 'GET', data: body || undefined,
    headers: { Authorization: `Bearer ${DEV_KEY}`, ...(project ? { 'X-Project-ID': project } : {}) } });
  expect(answer.ok(), `${path}: ${answer.status()} ${await answer.text()}`).toBe(true);
  return answer.json();
}

test('the page keeps no key, runs no script but its own, and still shows previews and plugin panels', async ({ devPage: page }) => {
  const project = (await call(page, '/api/v1/projects/', null)).results[0].id;
  await call(page, '/api/v1/plugins/install/', { bundled: 'training-planner' }, project);
  // Saving a conversation needs a real model, so the list is a stand-in. Everything the test is about is real.
  await page.route('**/api/v1/chat-conversations/*', route => route.fulfill({ json: { count: 1, next: null, previous: null, results: [{
    conversation_id: '00000000-0000-7000-8000-000000000001', title: 'A page to look at', revision_no: 1, configuration: {}, reply_ratings: [],
    messages: [{ role: 'user', content: 'Write a page' }, { role: 'assistant', content: `Here:

\`\`\`html
${HTML}
\`\`\`` }] }] } }));

  await page.goto('/#training');
  await expect(page.frameLocator('iframe[title^="Memory and time planner"]').getByText('Model size')).toBeVisible();

  await page.goto('/#chat');
  await page.getByText('Saved conversations', { exact: true }).click();
  await page.getByLabel('Saved conversation', { exact: true }).selectOption({ label: 'A page to look at' });
  await expect(page.frameLocator('iframe[title="HTML preview"]').locator('body')).toHaveText(/The preview runs.*without storage.*without network/);

  expect(await page.evaluate(() => JSON.stringify([{ ...localStorage }, { ...sessionStorage }, document.cookie]))).not.toContain(DEV_KEY);
  expect(await page.evaluate(() => new Promise(resolve => {
    const script = document.createElement('script'); script.textContent = 'window.added = true'; document.body.append(script);
    setTimeout(() => resolve('added' in window), 200);
  }))).toBe(false);

  await page.goto('/#overview');
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Home', level: 1 })).toBeVisible();
  await page.locator('header summary[title="Settings"]').click();
  await page.getByRole('button', { name: 'Disconnect this browser' }).click();
  await expect(page.getByText('Your examples, your test, your model.')).toBeVisible();
  await page.reload();
  await expect(page.getByText('Your examples, your test, your model.')).toBeVisible();
});
