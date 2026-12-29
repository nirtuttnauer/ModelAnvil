import { expect, openPage, signUp, test, uniqueEmail } from './fixtures';
import { tickets } from './tickets';

// Reading, checking, splitting and scoring use the real API. Only the models and the trainer are
// stand-ins (scripts/e2e_builds.py), so this journey needs no GPU.
test('a build from my own file: labels, checks, fixes, split and scorecard', async ({ page }) => {
  // The build saves after every answer, and all tests share one SQLite file, so it slows down beside tests that write a lot.
  test.setTimeout(180_000);
  await signUp(page, { name: 'Data Owner', email: uniqueEmail(), password: 'my-own-rows-123' });
  await openPage(page, 'training', 'Fine-tune');
  const card = page.locator('.describe-model');
  await expect(card.getByLabel('What should your model do?'), 'the page opens at the description').toBeInViewport({ ratio: 1 });
  await card.getByLabel('What should your model do?').fill('Sort support tickets for our team');

  const choose = card.getByRole('region', { name: 'Use my examples' });
  await choose.getByLabel('A file from this computer').setInputFiles({ name: 'tickets.csv', mimeType: 'text/csv', buffer: Buffer.from(tickets()) });
  await choose.getByLabel('Training data structure').selectOption('prompt_response');
  await choose.getByLabel('Prompt column').selectOption({ label: 'ticket' });
  await choose.getByLabel('Response column').selectOption({ label: 'team' });
  await expect(choose.getByText('204 rows can be read', { exact: false })).toBeVisible();
  await card.getByRole('button', { name: 'Draft my model' }).click();

  // The labels and their counts come from the file.
  const panel = card.getByRole('region', { name: 'Your examples' });
  await expect(panel.getByText('tickets, version 1')).toBeVisible({ timeout: 20_000 });
  await expect(panel.getByRole('row', { name: 'billing 67' })).toBeVisible();
  await expect(card.getByText(/202 of your 204 rows are used: 172 to train on and 30 for the blind test/)).toBeVisible();

  // Joining a label and removing the contradiction each make a new version, and can be undone.
  await panel.getByRole('button', { name: 'Join into "billing"' }).click();
  await expect(panel.getByText('tickets, version 2')).toBeVisible();
  await expect(panel.getByRole('row', { name: 'billing 69' })).toBeVisible();
  await panel.getByRole('button', { name: 'Undo' }).click();
  await expect(panel.getByRole('row', { name: 'Billing Few rows 2' })).toBeVisible();
  await panel.getByRole('button', { name: 'Join into "billing"' }).click();
  await expect(panel.getByRole('row', { name: 'billing 69' })).toBeVisible();
  await expect(panel.getByText('Password reset mail never comes')).toHaveCount(2);
  await panel.getByRole('button', { name: 'Remove these 2 rows' }).click();
  await expect(panel.getByText('No problems found in 204 rows.')).toBeVisible();

  await card.getByLabel('Let me approve the test cases first').uncheck();
  await card.getByRole('button', { name: 'Build it overnight' }).click();

  // Every row is accounted for, and the score comes from the person's own rows.
  // The start opens the page of the new model, which shows the build while it runs.
  await expect(page).toHaveURL(/#model\//);
  const build = page.locator('.build-progress');
  const rows = build.getByRole('region', { name: 'Your examples' });
  await expect(rows.locator('[data-count="test"]')).toHaveText('Blind test30', { timeout: 30_000 });
  await expect(rows.locator('[data-count="train"]')).toHaveText('Trained on172');
  await expect(rows.locator('[data-count="left_out"]')).toHaveText('Left out2');
  await expect(rows.locator('[data-count="teacher"]')).toHaveText('Added by a teacher model0');
  const score = build.getByRole('region', { name: 'Scorecard' });
  await expect(score.getByText('Better than the base model')).toBeVisible({ timeout: 100_000 });
  await expect(score.getByText('The score measures agreement with their answers.', { exact: false })).toBeVisible();
});

test('the start waits for the labels to be settled, and removing the examples goes back to a described build', async ({ page }) => {
  await signUp(page, { name: 'Label Owner', email: uniqueEmail(), password: 'my-own-rows-123' });
  await openPage(page, 'training', 'Fine-tune');
  const card = page.locator('.describe-model');
  await card.getByLabel('What should your model do?').fill('Sort support tickets into billing, bugs and refunds');
  await card.getByLabel('A file from this computer').setInputFiles({ name: 'support.csv', mimeType: 'text/csv',
    buffer: Buffer.from(tickets().split('\n').slice(0, 201).join('\n').replace('Ticket,Team', 'message,label')
      .replace('Aster Haifa order 1000', 'Write to sam@example.com about order 1000')) });
  await expect(card.getByText('200 rows can be read', { exact: false })).toBeVisible();
  await card.getByRole('button', { name: 'Draft my model' }).click();
  await expect(card.getByText('Your description and your file name different labels')).toBeVisible({ timeout: 20_000 });
  await expect(card.getByRole('button', { name: 'Choose which labels to use first' })).toBeDisabled();
  await card.getByRole('button', { name: 'Use the labels in my file' }).click();
  await expect(card.getByRole('button', { name: 'Build it overnight' })).toBeEnabled();
  // Rows stay on this computer, so private details are a note beside the start and not one more thing to accept.
  const note = card.locator('.own-checks [data-severity="note"]');
  await expect(note).toContainText('Note: Likely private details');
  await expect(note).toContainText('Write to sam@example.com about order 1000');
  await expect(note).toContainText('never sent to a teacher model');
  await expect(note.getByRole('checkbox')).toHaveCount(0);

  await card.getByRole('button', { name: 'Build without them' }).click();
  await expect(card.getByRole('region', { name: 'Your examples' })).toHaveCount(0);
  await expect(card.getByLabel('Training examples')).toBeVisible();

  // The same file again: its name is taken, so this copy is saved under a dated one.
  await card.getByRole('button', { name: 'Edit description' }).click();
  await card.getByLabel('A file from this computer').setInputFiles({ name: 'support.csv', mimeType: 'text/csv',
    buffer: Buffer.from('message,label\nhello there,a\ngood morning,a\nnice to meet you,a\nbye now,b\nsee you soon,b\nuntil tomorrow,b\n') });
  await card.getByRole('button', { name: 'Draft my model' }).click();
  await expect(card.getByText(/support \d{4}-\d\d-\d\d .*, version 1/)).toBeVisible({ timeout: 20_000 });
  const tooFew = card.locator('.own-checks [data-severity="blocking"]');
  await expect(tooFew).toContainText('hello there');
  await expect(tooFew.getByRole('button', { name: 'Choose other examples' })).toBeVisible();
  await expect(card.getByRole('button', { name: 'Fix first: Too few rows' })).toBeDisabled();
});

test('my rows make a test within a minute, and a second model from them is scored on the same test', async ({ page }) => {
  test.setTimeout(240_000);
  await signUp(page, { name: 'Test Owner', email: uniqueEmail(), password: 'my-own-rows-123' });
  await openPage(page, 'training', 'Fine-tune');
  const card = page.locator('.describe-model');
  await card.getByLabel('What should your model do?').fill('Sort support tickets for our team');
  await card.getByLabel('A file from this computer').setInputFiles({ name: 'team.csv', mimeType: 'text/csv',
    buffer: Buffer.from(tickets().split('\n').slice(0, 201).join('\n').replace('Ticket,Team', 'message,label')) });
  await expect(card.getByText('200 rows can be read', { exact: false })).toBeVisible();
  await card.getByRole('button', { name: 'Draft my model' }).click();
  await expect(card.getByText(/200 of your 200 rows are used: 170 to train on and 30 for the blind test/)).toBeVisible({ timeout: 20_000 });
  await expect(card.getByLabel('Blind test', { exact: true }), 'no approved test yet').toHaveCount(0);

  // The test waits for its check within a minute, and approving it is the last thing the build asks for.
  await card.getByRole('button', { name: 'Build it overnight' }).click();
  const started = Date.now();
  const build = page.locator('.build-progress');
  await expect(build.getByRole('heading', { name: 'Check the blind test' })).toBeVisible({ timeout: 60_000 });
  test.info().annotations.push({ type: 'test ready after', description: `${((Date.now() - started) / 1000).toFixed(1)} s` });
  await build.getByRole('button', { name: 'Approve and train' }).click();
  await expect(build.getByText('Better than the base model', { exact: true })).toBeVisible({ timeout: 120_000 });

  // The same rows again, scored on the approved test: nothing is set aside, and the tested rows stay out of training.
  await openPage(page, 'training', 'Fine-tune');
  await card.getByLabel('What should your model do?').fill('Sort support tickets for our team');
  await card.getByLabel('Or examples you saved before').selectOption({ label: 'team' });
  await card.getByRole('button', { name: 'Draft my model' }).click();
  await card.getByLabel('Blind test', { exact: true }).selectOption({ index: 1 });
  await expect(card.getByText(/170 of your 200 rows are used to train on\. The approved blind test is used/)).toBeVisible();
  await expect(card.getByText('30 of your rows match its cases', { exact: false })).toBeVisible();
  await card.getByRole('button', { name: 'Build it overnight' }).click();
  // One runner moves every build of the suite in turn, so its first step may wait.
  const rows = build.getByRole('region', { name: 'Your examples' });
  await expect(rows.locator('[data-count="train"]')).toHaveText('Trained on170', { timeout: 90_000 });
  await expect(rows.locator('[data-count="left_out"]')).toHaveText('Left out30');
  await expect(rows.locator('[data-count="test"]')).toHaveCount(0);
  await expect(build.getByText(/Uses version 1 of "Blind test of/)).toBeVisible();
});

test('a Hebrew file with a Hebrew model name needs no manual matching', async ({ page }) => {
  await signUp(page, { name: 'Hebrew Owner', email: uniqueEmail(), password: 'my-own-rows-123' });
  await openPage(page, 'training', 'Fine-tune');
  const card = page.locator('.describe-model');
  await card.getByLabel('What should your model do?').fill('למיין פניות תמיכה לפי נושא');
  const file = (header: string) => ({ name: 'פניות.csv', mimeType: 'text/csv', buffer: Buffer.from(tickets().split('\n').slice(0, 201).join('\n').replace('Ticket,Team', header)) });
  await card.getByLabel('A file from this computer').setInputFiles({ name: 'three.csv', mimeType: 'text/csv', buffer: Buffer.from('מה כתבו,צוות,מי שלח\nשלום,חיוב,דנה\nתודה,תקלות,דנה\n') });
  await expect(card.getByText('The column names don’t show which column holds the message', { exact: false })).toBeVisible();
  await expect(card.getByText('add messages, prompt and response columns', { exact: false }), 'not one error for each row').toHaveCount(0);
  await card.getByLabel('A file from this computer').setInputFiles(file('מה כתבו,צוות'));
  await expect(card.getByText('We took “מה כתבו” as the message and “צוות” as the answer.', { exact: false })).toBeVisible();
  await card.getByLabel('A file from this computer').setInputFiles(file('הודעה,נושא'));
  await expect(card.getByLabel('Prompt column')).toHaveValue('הודעה');
  await expect(card.getByLabel('Response column')).toHaveValue('נושא');
  await expect(card.getByText('200 rows can be read', { exact: false })).toBeVisible();
  await card.getByRole('button', { name: 'Draft my model' }).click();
  const name = card.getByLabel('Name', { exact: true });
  await name.fill('--');
  await expect(card.getByText('Give the model a name with at least one letter or digit.')).toBeVisible({ timeout: 20_000 });
  await expect(card.getByRole('button', { name: 'Name the model first' })).toBeDisabled();
  await name.fill('מיון פניות');
  await card.getByRole('button', { name: 'Build it overnight' }).click();
  await expect(page).toHaveURL(/#model\//);
  await expect(page.getByRole('heading', { name: 'מיון פניות' }).first()).toBeVisible();
});
