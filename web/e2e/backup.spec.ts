import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer, type AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, openSettingsMenu, test, type Page } from './fixtures';

// The real desktop backend with real files. This test is the desktop shell: it answers the folder window
// and starts the backend again when the workspace asks for a restart. Docs: docs/engineering/workspace-backup.md.
const python = process.env.E2E_PYTHON || (existsSync('../.venv/bin/python') ? '../.venv/bin/python' : 'python3');
const axeSource = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
const PASSWORD = 'correct horse battery';

/** Tests run side by side, so each one gets its own port and keeps it over a restart. */
function freePort(): Promise<number> {
  return new Promise(resolve => {
    const probe = createServer().listen(0, '127.0.0.1', () => {
      const { port } = probe.address() as AddressInfo;
      probe.close(() => resolve(port));
    });
  });
}

class Shell {
  readonly root = mkdtempSync(join(tmpdir(), 'modelanvil-e2e-desktop-'));
  readonly data = join(this.root, 'data');
  readonly drive = join(this.root, 'External drive');
  private child: ChildProcess | null = null;
  private port = 0;
  url = '';
  token = '';

  async start() {
    mkdirSync(this.drive, { recursive: true });
    this.port ||= await freePort();
    const child = spawn(python, ['../scripts/e2e_desktop.py', '--data-dir', this.data, '--port', String(this.port)], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.child = child;
    let output = '';
    child.stderr!.on('data', chunk => { output += chunk; });
    const ready = await new Promise<{ url: string; token: string }>((resolve, reject) => {
      let text = '';
      child.stdout!.on('data', chunk => {
        text += chunk;
        const line = /^MODELANVIL_DESKTOP_READY (.+)$/m.exec(text);
        if (line) resolve(JSON.parse(line[1]));
      });
      child.on('exit', code => reject(new Error(`The desktop backend stopped (${code}): ${output.slice(-2000)}`)));
    });
    this.url = ready.url; this.token = ready.token;
  }

  async stop() {
    const child = this.child;
    if (!child || child.exitCode !== null) return;
    child.removeAllListeners('exit');
    const gone = new Promise(resolve => child.on('exit', resolve));
    child.stdin!.end();
    await gone;
  }

  async request(): Promise<{ action: string; id: string }> {
    const path = join(this.data, 'backups', 'request.json');
    await expect.poll(() => existsSync(path)).toBe(true);
    const value = JSON.parse(readFileSync(path, 'utf8'));
    rmSync(path);
    return value;
  }

  /** The person picks a folder in the computer's own window. */
  async pick(path: string) {
    const asked = await this.request();
    expect(asked.action).toBe('choose');
    writeFileSync(join(this.data, 'backups', 'choice.json'), JSON.stringify({ id: asked.id, path }));
  }

  async open(page: Page) {
    await page.goto(this.url);
    await page.evaluate(token => localStorage.setItem('modelanvil_token', token), this.token);
    await page.goto(`${this.url}#overview`);
    await page.reload();
  }
}

const desktop = test.extend<{ shell: Shell }>({
  // eslint-disable-next-line no-empty-pattern
  shell: async ({}, use) => {
    const shell = new Shell();
    await shell.start();
    await use(shell);
    await shell.stop();
    rmSync(shell.root, { recursive: true, force: true });
  },
});

async function openBackup(page: Page) {
  await openSettingsMenu(page);
  await page.getByRole('button', { name: 'Back up and restore' }).click();
  return page.getByRole('dialog', { name: 'Back up and restore' });
}

desktop.describe('backup in the desktop app', () => {
  desktop.setTimeout(120_000);

  desktop('back up in three clicks, check it, restore it and switch', async ({ page, shell }) => {
    await shell.open(page);
    // The sample has a finished build and no backup, so the one reminder shows.
    await expect(page.getByText('Your first build is finished. Back it up.')).toBeVisible();

    const dialog = await openBackup(page); // click 1, after opening settings
    await expect(dialog.getByText('There is no backup yet.')).toBeVisible();
    await expect(dialog.getByText(/does not help if you lose the computer/)).toBeVisible();
    await dialog.getByRole('button', { name: 'Back up now' }).click(); // click 2
    await shell.pick(shell.drive); // click 3, in the computer's own window
    await expect(dialog.getByText('The backup is complete.')).toBeVisible();
    await expect(dialog.getByText(/^Last backup:/)).toBeVisible();
    expect(readdirSync(join(shell.drive, 'ModelAnvil backups', 'backups'))).toHaveLength(1);
    await expect(page.getByText('Your first build is finished. Back it up.')).toHaveCount(0);

    await dialog.getByLabel('Back up every week').check();
    await expect(dialog.getByText(/Next backup:/)).toBeVisible();

    await dialog.getByRole('button', { name: 'Check this backup' }).click();
    await expect(dialog.getByText('This backup is complete and undamaged. It holds: 2 models, 1 builds, 1 datasets, 1 deployments.')).toBeVisible();

    await dialog.getByRole('button', { name: 'Restore…' }).click();
    const confirm = dialog.getByRole('alertdialog');
    await expect(confirm).toContainText('Replace the workspace “Night shop”');
    await expect(confirm.getByRole('button', { name: 'Cancel' })).toBeFocused();
    await confirm.getByRole('button', { name: 'Replace “Night shop”' }).click();
    await dialog.getByRole('button', { name: 'Restart and switch' }).click();
    expect((await shell.request()).action).toBe('restart');
    await shell.stop();
    await shell.start();
    await shell.open(page);
    await expect(page.getByText(/^Your workspace was restored from the backup of/)).toBeVisible();
    await page.getByRole('button', { name: 'Dismiss' }).click();

    const again = await openBackup(page);
    await expect(again.getByRole('heading', { name: 'Earlier workspaces' })).toBeVisible();
    await again.getByRole('button', { name: 'Remove', exact: true }).click();
    await again.getByRole('button', { name: 'Remove for good' }).click();
    await expect(again.getByRole('heading', { name: 'Earlier workspaces' })).toHaveCount(0);
    expect(readdirSync(join(shell.data, 'previous-workspaces'))).toEqual([]);
  });

  desktop('move the model files to a drive, unplug it, and plug it in again', async ({ page, shell }) => {
    const openFiles = async () => {
      await openSettingsMenu(page);
      await page.getByRole('button', { name: 'Where files are kept', exact: true }).click();
      return page.getByRole('dialog', { name: 'Where files are kept' });
    };
    await shell.open(page);
    const dialog = await openFiles();
    await expect(dialog.getByRole('heading', { name: 'On this computer' })).toBeVisible();
    await dialog.getByRole('button', { name: 'Choose a folder and copy' }).click();
    await shell.pick(shell.drive);
    await expect(dialog.getByText('The copy is ready')).toBeVisible();
    await dialog.getByRole('button', { name: 'Restart and switch' }).click();
    expect((await shell.request()).action).toBe('restart');
    await shell.stop();
    await shell.start();
    await shell.open(page);
    await expect(page.getByText(/^Your files moved\./)).toBeVisible();
    await page.getByRole('button', { name: 'Dismiss' }).click();
    expect(existsSync(join(shell.drive, 'ModelAnvil files', 'artifacts'))).toBe(true);
    expect(existsSync(join(shell.data, 'storage', 'artifacts'))).toBe(false);

    // ModelAnvil opens without the drive and says what is missing.
    await shell.stop();
    renameSync(shell.drive, `${shell.drive} unplugged`);
    await shell.start();
    await shell.open(page);
    await expect(page.getByText('The drive with your model files is not connected')).toBeVisible();
    renameSync(`${shell.drive} unplugged`, shell.drive);
    await expect(page.getByText('The drive with your model files is not connected')).toHaveCount(0, { timeout: 15_000 });
    const again = await openFiles();
    await expect(again.getByRole('heading', { name: 'In a folder you chose' })).toBeVisible();
    await expect(again.getByRole('button', { name: 'Copy back to this computer' })).toBeVisible();
    await page.evaluate(axeSource);
    const violations = await page.evaluate(async () => (await (window as unknown as { axe: { run(target: Element, options: object): Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }> } })
      .axe.run(document.querySelector('dialog[open]')!, { runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag22aa'] } })).violations.map(found => `${found.id}: ${found.nodes[0].target}`));
    expect(violations).toEqual([]);
  });

  desktop('with the keyboard, right to left, on a phone and with a password', async ({ page, shell }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(() => localStorage.setItem('modelanvil_locale', 'he'));
    await shell.open(page);
    await page.locator('details.settings-menu > summary').focus();
    await page.keyboard.press('Enter');
    const entry = page.getByRole('button', { name: 'גיבוי ושחזור' });
    await entry.focus();
    await page.keyboard.press('Enter');
    const dialog = page.getByRole('dialog', { name: 'גיבוי ושחזור' });
    await expect(page.locator('html')).toHaveAttribute('dir', 'rtl');

    const reach = async (name: string, role: 'checkbox' | 'button' = 'button') => {
      const target = dialog.getByRole(role, { name });
      for (let presses = 0; presses < 40; presses += 1) {
        if (await target.evaluate(element => element === document.activeElement)) return;
        await page.keyboard.press('Tab');
      }
      throw new Error(`Tab never reached ${name}`);
    };
    await reach('הגנו על הגיבוי בסיסמה', 'checkbox');
    await page.keyboard.press('Space');
    await page.keyboard.press('Tab');
    await page.keyboard.type(PASSWORD);
    await page.keyboard.press('Tab');
    await page.keyboard.type(PASSWORD);
    await page.keyboard.press('Enter');
    await shell.pick(shell.drive);
    await expect(dialog.getByText('הגיבוי הושלם.')).toBeVisible();
    expect(existsSync(join(shell.drive, 'ModelAnvil backups (password)'))).toBe(true);

    const overflow = await page.evaluate(() => {
      const body = document.querySelector('dialog[open]')!;
      return [document.documentElement.scrollWidth - innerWidth, body.scrollWidth - body.clientWidth];
    });
    expect(Math.max(...overflow)).toBeLessThanOrEqual(1);
    await page.evaluate(axeSource);
    const violations = await page.evaluate(async () => (await (window as unknown as { axe: { run(target: Element, options: object): Promise<{ violations: { id: string; nodes: { target: string[] }[] }[] }> } })
      .axe.run(document.querySelector('dialog[open]')!, { runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag22aa'] } })).violations.map(found => `${found.id}: ${found.nodes[0].target}`));
    expect(violations).toEqual([]);
    await page.keyboard.press('Escape');
    await expect(dialog).toBeHidden();
  });
});
