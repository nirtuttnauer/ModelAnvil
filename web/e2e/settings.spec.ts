import { expect, openPage, openSettingsMenu, projectSwitcher, signUp, test, uniqueEmail } from './fixtures';

test.describe('settings', () => {
  test.beforeEach(async ({ page }) => {
    await signUp(page, { name: 'Settings Tester', email: uniqueEmail(), password: 'tune-the-knobs-1' });
    await openPage(page, 'overview', 'Project overview');
  });

  test('theme and density persist across reloads', async ({ page }) => {
    await openSettingsMenu(page);
    await page.getByRole('group', { name: 'Color theme' }).getByRole('button', { name: 'Dark' }).click();
    await page.getByRole('group', { name: 'Layout density' }).getByRole('button', { name: 'Comfortable' }).click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    await expect(page.locator('html')).toHaveAttribute('data-density', 'comfortable');

    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    await expect(page.locator('html')).toHaveAttribute('data-density', 'comfortable');
  });

  test('save project privacy settings', async ({ page }) => {
    await openSettingsMenu(page);
    await page.getByRole('button', { name: 'Workspace settings' }).click();
    const dialog = page.getByRole('dialog', { name: 'Workspace settings' });
    await dialog.getByText('Privacy and data').click();
    await expect(dialog.getByLabel('Run this project offline')).toBeVisible();
    await dialog.getByLabel('Run this project offline').check();
    await dialog.getByLabel('Interaction measurement retention (days)').fill('14');
    await dialog.getByRole('button', { name: 'Save privacy settings' }).click();
    await expect(dialog.getByText('Project privacy settings saved.')).toBeVisible();

    await dialog.getByRole('button', { name: 'Reload privacy settings' }).click();
    await expect(dialog.getByLabel('Run this project offline')).toBeChecked();
    await expect(dialog.getByLabel('Interaction measurement retention (days)')).toHaveValue('14');
  });

  test('create a second project and switch to it', async ({ page }) => {
    const project = projectSwitcher(page);
    await project.click();
    await page.getByRole('option', { name: 'New project' }).click();
    const dialog = page.getByRole('dialog').filter({ hasText: /project/i }).last();
    await dialog.getByRole('textbox').first().fill('Second experiment');
    await dialog.getByRole('button', { name: /create/i }).click();
    await expect(project).toContainText('Second experiment');
    await project.click();
    await page.getByRole('option', { name: 'My first fine-tune' }).click();
    await expect(project).toContainText('My first fine-tune');
  });
});
