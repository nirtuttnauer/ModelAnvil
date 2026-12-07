import { expect, openPage, signUp, test, uniqueEmail } from './fixtures';

test('register a protected evaluation suite and hand it to a new evaluation', async ({ page }) => {
  await signUp(page, { name: 'Eval Tester', email: uniqueEmail(), password: 'held-out-cases-1' });
  await openPage(page, 'evaluation', 'Evaluate');
  // Fun touches are on by default, so empty states show their playful title.
  await expect(page.getByText('Nothing put to the test yet').first()).toBeVisible();

  await page.getByRole('button', { name: 'Register evaluation suite' }).click();
  const register = page.getByRole('dialog', { name: 'Register evaluation suite' });
  await register.getByLabel('Suite name').fill('Password help checks');
  await register.getByRole('textbox', { name: 'Source group', exact: true }).fill('faq-reset');
  await register.getByRole('textbox', { name: 'Input prompt', exact: true }).fill('How do I reset my password?');
  await register.getByRole('textbox', { name: 'Expected response', exact: true }).fill('Open Settings');
  await register.getByRole('button', { name: 'Add case' }).click();
  const cases = register.getByRole('textbox', { name: 'Input prompt', exact: true });
  await expect(cases).toHaveCount(2);
  await register.getByRole('textbox', { name: 'Source group', exact: true }).nth(1).fill('faq-email');
  await cases.nth(1).fill('How do I change my email?');
  await register.getByRole('textbox', { name: 'Expected response', exact: true }).nth(1).fill('Account settings');
  await register.getByRole('button', { name: 'Pin evaluation suite' }).click();
  await expect(register).toBeHidden({ timeout: 20_000 });

  // Pinning a suite hands off straight to a new evaluation with that suite selected.
  const create = page.locator('dialog[open]').filter({ has: page.getByRole('heading', { name: 'New evaluation' }) });
  await expect(create).toBeVisible();
  await expect(create.getByLabel('Evaluation suite version').locator('option:checked')).toHaveText(/^Password help checks · r1 · 2 cases/);
  await expect(create.getByRole('button', { name: 'Create evaluation configuration' })).toBeDisabled();
  await create.getByRole('button', { name: 'Cancel' }).click();
  await expect(create).toBeHidden();
});
