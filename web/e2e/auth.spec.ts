import { expect, openSettingsMenu, projectSwitcher, signUp, test, uniqueEmail } from './fixtures';

test.describe('accounts', () => {
  test('sign up, sign out and sign back in', async ({ page }) => {
    const account = { name: 'Ada Lovelace', email: uniqueEmail(), password: 'analytical-engine-1843' };
    await signUp(page, account);
    await expect(page.getByText('Ada Lovelace workspace').first()).toBeVisible();
    await expect(projectSwitcher(page)).toContainText('My first fine-tune');
    // A new account starts on the Get started guide.
    await expect(page.getByRole('heading', { level: 1, name: 'From zero to your first reply in a few minutes.' })).toBeVisible();

    // The session survives a reload.
    await page.reload();
    await expect(page.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();

    await openSettingsMenu(page);
    await page.getByRole('button', { name: 'Sign out' }).click();
    await expect(page.getByRole('heading', { name: 'Create your workspace' })).toBeVisible();

    await page.getByRole('button', { name: 'Already have an account? Sign in' }).click();
    await expect(page.getByRole('heading', { name: 'Welcome back' })).toBeVisible();
    await page.getByLabel('Email').fill(account.email);
    await page.getByLabel('Password').fill(account.password);
    await page.getByRole('button', { name: 'Sign in' }).click();
    await expect(page.getByText('Ada Lovelace workspace').first()).toBeVisible();
  });

  test('invite teammates with roles and join with the code', async ({ page, browser }) => {
    await signUp(page, { name: 'Team Owner', email: uniqueEmail(), password: 'team-owner-password-1' });
    await page.goto('/#overview');
    await page.locator('summary', { hasText: 'Team access' }).first().click();
    const codes: string[] = [];
    const teammates = [{ email: uniqueEmail(), role: 'engineer' }, { email: uniqueEmail(), role: 'viewer' }];
    for (const teammate of teammates) {
      await page.getByLabel('Teammate email').fill(teammate.email);
      await page.getByLabel('Role', { exact: true }).selectOption(teammate.role);
      await page.getByRole('button', { name: 'Create invitation' }).click();
      const code = page.getByLabel('Invitation code');
      await expect(code).not.toHaveValue('');
      codes.push(await code.inputValue());
      await page.getByRole('button', { name: 'Hide invitation code' }).click();
    }
    await expect(page.getByText('Invitations (2 pending)')).toBeVisible();

    const guest = await browser.newPage();
    await guest.goto('/');
    await guest.getByRole('button', { name: 'Have an invitation code? Join your team' }).click();
    await expect(guest.getByRole('heading', { name: 'Join your team' })).toBeVisible();
    await guest.getByLabel('Your name').fill('New Engineer');
    await guest.getByLabel('Email').fill(teammates[0].email);
    await guest.getByLabel('Invitation code').fill(codes[0]);
    await guest.getByLabel('Password').fill('new-engineer-password-1');
    await guest.getByRole('button', { name: 'Join workspace' }).click();
    await expect(guest.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();
    await expect(guest.getByText('Team Owner workspace').first()).toBeVisible();
    await guest.close();

    await page.reload();
    await page.locator('summary', { hasText: 'Team access' }).first().click();
    await expect(page.getByRole('combobox', { name: `Role for ${teammates[0].email}` })).toHaveValue('engineer');
    await expect(page.getByText('Invitations (1 pending)')).toBeVisible();
  });

  test('wrong password shows an error and keeps the form', async ({ page }) => {
    const account = { name: 'Grace Hopper', email: uniqueEmail(), password: 'compiler-a0-1952' };
    await signUp(page, account);
    await openSettingsMenu(page);
    await page.getByRole('button', { name: 'Sign out' }).click();

    await page.getByRole('button', { name: 'Already have an account? Sign in' }).click();
    await page.getByLabel('Email').fill(account.email);
    await page.getByLabel('Password').fill('not-the-password');
    await page.getByRole('button', { name: 'Sign in' }).click();
    await expect(page.getByRole('alert')).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Welcome back' })).toBeVisible();
    await expect(page.getByLabel('Email')).toHaveValue(account.email);
  });

  test('sign-up asks for a long enough password', async ({ page }) => {
    await page.goto('/');
    await page.getByLabel('Your name').fill('Short Password');
    await page.getByLabel('Email').fill(uniqueEmail());
    await page.getByLabel('Password').fill('short');
    await page.getByRole('button', { name: 'Create account' }).click();
    // The browser blocks the submit, so the account is never created.
    await expect(page.getByRole('heading', { name: 'Create your workspace' })).toBeVisible();
    expect(await page.getByLabel('Password').evaluate((input: HTMLInputElement) => input.validity.tooShort)).toBe(true);
  });

  test('connect an existing workspace with an API key', async ({ page }) => {
    await page.goto('/');
    await page.getByText('Connect an existing workspace with an API key').click();
    await page.getByLabel('Organization API key').fill('mkv_dev_master_key_for_local_testing_12345');
    await page.getByRole('button', { name: 'Connect workspace' }).click();
    await expect(page.getByText('Default Organization').first()).toBeVisible();
  });
});
