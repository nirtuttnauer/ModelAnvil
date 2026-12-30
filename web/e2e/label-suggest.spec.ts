import { ECHO_PROVIDER, axeViolations, expect, openPage, test, unique } from './fixtures';

/** A model suggests labels, a person answers. The fake provider in scripts/e2e_server.py knows billing and login words and guesses on the rest. */
test('a model suggests, what it is unsure about comes first, alike items go together, and a correction becomes a rule', async ({ devPage: page }, info) => {
  test.setTimeout(150_000);
  const mark = unique('t');
  const texts = [
    ...Array.from({ length: 14 }, (_, n) => `Please check the charge on my card, order ${n} ${mark}`), ...Array.from({ length: 6 }, (_, n) => `I forgot my password, account ${n} ${mark}`),
    `Do you open on Sunday ${mark}`, `Thanks for everything ${mark}`,
  ];
  await openPage(page, 'label', 'Label');
  await page.getByRole('button', { name: 'Paste text' }).click();
  await page.getByLabel('One item on each line').fill(texts.join('\n'));
  await page.getByRole('button', { name: 'Continue' }).click();
  await page.getByLabel('What do you want to know about each item?').fill('What is this about?');
  for (const label of ['Billing', 'Login', 'Other']) { await page.getByLabel('Labels', { exact: true }).fill(label); await page.keyboard.press('Enter'); }
  await page.getByRole('button', { name: 'Start labeling' }).click();
  await expect(page.locator('.label-stage')).toBeVisible();

  // The dialog says what leaves the computer before anything does.
  // A single model on this computer is offered, never chosen.
  await page.route('**/api/v1/inference/models/', async route => {
    const reply = await route.fetch(), body = await reply.json();
    await route.fulfill({ response: reply, json: { ...body, data: [{ id: 'only-one', object: 'model', name: 'Only model here', owned_by: 'modelanvil', devices: ['cpu'] }, ...body.data.filter((model: { owned_by: string }) => model.owned_by === 'external-provider')] } });
  });
  await page.getByRole('button', { name: 'Let a model suggest labels' }).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByRole('radio', { name: /Only model here/ })).not.toBeChecked();
  await expect(dialog.getByRole('button', { name: 'Start suggesting' })).toBeDisabled();
  await dialog.getByRole('radio', { name: new RegExp(ECHO_PROVIDER) }).check();
  await expect(dialog).toContainText('receives the question, the labels, the rules, the texts in this room');
  await page.screenshot({ path: info.outputPath('choose.png') });
  expect(await axeViolations(page)).toEqual([]);
  await dialog.getByRole('button', { name: 'Start suggesting' }).click();
  await expect(page.locator('.label-ai')).toContainText('2 it is unsure about come first', { timeout: 60_000 });
  await expect(page.locator('.label-ai')).not.toContainText('still to read', { timeout: 60_000 });

  // The next item is one the model was not sure of. Its number key answers it, whatever was suggested.
  await page.getByRole('button', { name: 'Skip' }).click();
  for (const _ of [1, 2]) {
    await expect(page.locator('.label-text')).toContainText(/Sunday|Thanks/);
    const seen = await page.locator('.label-text').innerText();
    await page.keyboard.press('3');
    await expect(page.locator('.label-text')).not.toHaveText(seen);
  }
  await expect(page.locator('.label-ai')).not.toContainText('unsure');

  // Alike items: one is unticked, the rest become this person's answers.
  await page.getByRole('button', { name: 'Answer alike items at once' }).click();
  await expect(page.getByRole('heading', { name: /Are these all Billing/ })).toBeVisible();
  const lines = page.locator('.label-group-list li'), count = await lines.count();
  expect(count).toBeGreaterThan(4);
  const left = await lines.first().innerText();
  await lines.first().getByRole('checkbox').uncheck();
  await page.screenshot({ path: info.outputPath('group.png') });
  expect(await axeViolations(page)).toEqual([]);
  await page.getByRole('button', { name: `Yes, ${count - 1} are Billing` }).click();
  await expect(page.getByText(`${2 + count - 1} of 22 settled`)).toBeVisible();
  await page.getByRole('button', { name: 'Back to one by one' }).click();

  // The unticked item is still open. Enter accepts a suggestion, another number corrects it.
  await page.getByRole('button', { name: 'Items', exact: true }).click();
  await page.getByRole('button', { name: left.trim() }).click();
  await expect(page.locator('.label-suggested')).toContainText('Billing');
  await page.screenshot({ path: info.outputPath('suggested.png') });
  expect(await axeViolations(page)).toEqual([]);
  await page.keyboard.press('3');
  await expect(page.getByText('Your answer is saved.')).toBeVisible();

  // Where the model and the team differ, the model writes a rule and a person has the last word.
  await page.getByRole('button', { name: 'Results', exact: true }).click();
  await page.getByRole('listitem').filter({ hasText: 'Model:' }).filter({ hasText: 'team: Other' }).getByRole('button', { name: 'Suggest a rule' }).first().click();
  const rule = page.getByLabel('A rule for the whole room');
  await expect(rule).toHaveValue(/Anything about an invoice is Billing/);
  await rule.fill('A charge somebody only asks about is Other.');
  await page.screenshot({ path: info.outputPath('rule.png') });
  expect(await axeViolations(page)).toEqual([]);
  await page.getByRole('button', { name: 'Add the rule' }).click();
  await expect(page.getByText('The rule is added.')).toBeVisible();
  await page.getByRole('group', { name: 'Parts of the room' }).getByRole('button', { name: 'Label', exact: true }).click();
  await expect(page.locator('.label-rules')).toContainText('A charge somebody only asks about is Other.');

  await page.getByRole('button', { name: 'Stop suggesting' }).click();
  await expect(page.getByRole('button', { name: 'Let a model suggest labels' })).toBeVisible();
});
