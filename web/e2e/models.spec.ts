import { expect, fixture, openPage, signUp, test, uniqueEmail } from './fixtures';

test('import a local GGUF model', async ({ page }) => {
  await signUp(page, { name: 'Model Tester', email: uniqueEmail(), password: 'import-a-model-1' });
  await openPage(page, 'models', 'Models');
  // With no models the page opens on Discover; the library lives under "My models".
  await page.getByRole('tab', { name: /My models/ }).click();
  // Fun touches are on by default, so empty states show their playful title.
  await expect(page.getByText('Your workshop is empty')).toBeVisible();

  await page.getByRole('button', { name: 'Add model' }).first().click();
  const dialog = page.getByRole('dialog', { name: 'Add a model' });
  await dialog.getByRole('tab', { name: 'Local files' }).or(dialog.getByRole('button', { name: 'Local files' })).or(dialog.getByRole('radio', { name: 'Local files' })).first().click();
  await dialog.getByLabel('Model name').fill('Tiny E2E GGUF');
  await dialog.getByLabel('Model license').fill('Apache-2.0');
  await dialog.getByLabel('Model files').setInputFiles(fixture('tiny-e2e.gguf'));
  await dialog.getByLabel('I have reviewed and accept the model’s license and access terms.').check();
  await dialog.getByRole('button', { name: 'Import model' }).click();

  await expect(dialog).toBeHidden({ timeout: 30_000 });
  await expect(page.getByText('Tiny E2E GGUF').first()).toBeVisible();
  await expect(page.getByText('Your workshop is empty')).toHaveCount(0);
});
