import { BUILDS_KEY, expect, test } from './fixtures';
import { api, type Build } from './builds';

/** From a wrong answer in an app to a better version, and back. Only the teacher, the trainer and the model's weights are
 * stand-ins (scripts/e2e_builds.py), so it needs no GPU; reports, corrections, comparing and deploying are the real thing. */

const MESSAGES: [string, string][] = [
  ["Where can I see last month's bill", 'billing'], ['The map view is upside down', 'technical'], ['Do you charge for seats I removed', 'billing'],
  ['Two step sign in never asks me anything', 'access'], ['Dark mode turns text black', 'technical'], ['Someone changed my login phone number', 'access']];

test('a wrong answer is reported, corrected, trained on, compared, switched to and rolled back', async ({ page }) => {
  test.setTimeout(240_000); // two builds, and one runner moves every build of the suite in turn
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  const name = `loop-${Date.now().toString(36)}`;
  const { spec, teachers } = await api<{ spec: Record<string, unknown>; teachers: { id: string }[] }>(page, 'POST', '/api/v1/model-specs/draft/', { description: 'Sort support tickets into billing, access and technical' });
  const first = await api<Build>(page, 'POST', '/api/v1/model-builds/', { spec: { ...spec, name, examples: 12, test_cases: 30 }, review: 'skip', deploy: 'if_better', teacher_model: teachers.find(item => item.id !== 'this_computer')!.id });
  const read = () => api<Build & { deployment: string | null; model: { id: string } }>(page, 'GET', `/api/v1/model-builds/${first.build_id}/`);
  await expect.poll(async () => { const build = await read(); return build.error || build.deployment || build.status; }, { timeout: 100_000 }).toBe(name);
  const { model } = await read();

  // The app: one key and one model name from here to the end.
  const ask = async (message: string) => {
    let reply!: { id: string; choices: { message: { content: string } }[] };
    // This computer answers one request at a time and tells apps to try again; another test may be asking.
    await expect(async () => { reply = await api(page, 'POST', '/api/v1/inference/chat/completions', { model: name, messages: [{ role: 'user', content: message }] }); }).toPass({ timeout: 20_000 });
    return { id: reply.id, answer: reply.choices[0].message.content };
  };
  const wrong: { message: string; right: string; before: string }[] = [];
  for (const [message, right] of MESSAGES) {
    const { id, answer } = await ask(message);
    if (answer === right) continue;
    await api(page, 'POST', '/api/v1/failures/', { deployment: name, completion_id: id, messages: [{ role: 'user', content: message }], reply: answer, reason: 'wrong' });
    wrong.push({ message, right, before: answer });
  }
  expect(wrong.length, 'twelve rows are too few to get all of these right').toBeGreaterThan(0);

  // A person picks the right label in the Inbox.
  await page.goto('/#inbox');
  for (const { message, right } of wrong) {
    const report = page.locator('.inbox-item').filter({ hasText: message }).filter({ hasText: name });
    await report.getByRole('button', { name: right, exact: true }).click();
    await report.getByRole('button', { name: 'Save fix' }).click();
    await expect(report).toHaveCount(0);
  }

  // The model lists the corrections, and each one leads back to its report.
  await page.goto(`/#model/${model.id}`);
  const learn = page.getByRole('region', { name: 'Learn from mistakes' });
  await expect(learn.getByText('In the next version')).toHaveText(`${wrong.length} In the next version`);
  await learn.getByRole('listitem').filter({ hasText: wrong[0].message }).getByRole('link', { name: 'Open the report' }).click();
  await expect(page.locator('.inbox-item')).toHaveCount(1);
  await expect(page.locator('.inbox-item')).toContainText(wrong[0].message);
  await expect(page.getByText('Fixed: saved as a training example.')).toBeVisible();
  await page.goBack();

  // The plan first, then the build, and nothing goes live by itself.
  await learn.getByRole('button', { name: 'Plan the next version' }).click();
  await expect(learn.getByText('12 of 12 rows from version 1')).toBeVisible();
  await learn.getByRole('button', { name: 'Build version 2' }).click();
  const decide = page.getByRole('region', { name: 'Which version should your apps get?' });
  await expect(decide).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText(/Learned: \d of \d corrections? answered as corrected/)).toBeVisible();
  await expect(page.getByText(/cases? became wrong|No case became wrong/)).toBeVisible();
  expect((await ask(wrong[0].message)).answer, 'version 1 still answers').toBe(wrong[0].before);

  // The model's own address opens on the live version, and says first that version 2 waits.
  await page.goto('/#overview');
  await page.goto(`/#model/${model.id}`);
  const waits = page.getByText('Version 2 is ready and waits for a choice.');
  await expect(waits).toBeVisible();
  await expect(page.getByText('Your apps keep getting version 1 until then.')).toBeVisible();
  await expect(decide).toHaveCount(0);
  await page.getByRole('link', { name: 'See the result and choose' }).click();
  await page.getByRole('button', { name: 'Go to the choice' }).click();
  await expect(decide.getByRole('heading')).toBeFocused();
  await expect(decide.getByRole('heading')).toBeInViewport();

  // Home says the same, before and after the choice. Staying with version 1 takes the notice away at once.
  const home = async (version: number, says: RegExp) => {
    await page.goto('/#overview');
    await expect(page.getByRole('region', { name: 'Overnight builds' }).getByRole('listitem').filter({ hasText: `${name}, version ${version}` })).toContainText(says);
  };
  await home(2, /waiting for your choice/);
  const other = await page.context().newPage(), row = other.getByRole('listitem').filter({ hasText: `${name}, version 2` });
  await other.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await other.goto('/#overview');
  await expect(row).toContainText('waiting for your choice');
  await page.goto(`/#model/${model.id}?version=2`);
  await decide.getByRole('button', { name: 'Keep version 1' }).click();
  await expect(waits).toHaveCount(0);
  await other.evaluate(() => document.dispatchEvent(new Event('visibilitychange', { bubbles: true }))); // the reader comes back to the other tab
  await expect(row).toContainText('another version was kept');
  await other.close();
  await home(2, /another version was kept/);
  await home(1, /· live as/);
  await page.goto(`/#model/${model.id}?version=2`);

  await decide.getByRole('button', { name: 'Use version 2' }).click();
  const anyway = decide.getByRole('button', { name: 'Use version 2 anyway' }), live = page.getByText(`Version 2 is live as "${name}".`, { exact: false });
  await expect(anyway.or(live).first()).toBeVisible();
  if (await anyway.isVisible()) {
    const agree = decide.getByRole('checkbox');
    if (await agree.count()) await agree.check();
    await anyway.click();
  }
  await expect(live.first()).toBeVisible();
  for (const { message, right } of wrong) expect((await ask(message)).answer).toBe(right);

  await page.goto(`/#model/${model.id}`);
  await expect(page.getByRole('region', { name: 'Current model' })).toContainText('Version 2 is live');
  await expect(waits).toHaveCount(0);
  await home(1, /was live earlier/);
  await home(2, /· live as/);

  // Back to version 1: the same request, the old answer.
  await api(page, 'POST', `/api/v1/deployments/${name}/rollback/`, {});
  expect((await ask(wrong[0].message)).answer).toBe(wrong[0].before);
});
