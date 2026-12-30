import { expect, signUp, test, uniqueEmail } from './fixtures';

test('Home asks the server for each thing once, and little while nothing happens', async ({ page }) => {
  await signUp(page, { name: 'Once', email: uniqueEmail(), password: 'shared-data-123' });
  await page.goto('/#overview');
  const asked: string[] = [];
  page.on('request', request => {
    const url = new URL(request.url());
    if (request.method() === 'GET' && url.pathname.startsWith('/api/')) asked.push(url.pathname + url.search);
  });
  await page.reload();
  await expect(page.locator('.guide-card')).toBeVisible();
  await page.waitForTimeout(1500);
  expect(asked).toContain('/api/v1/model-builds/');
  expect(asked.filter((path, index) => asked.indexOf(path) !== index)).toEqual([]);

  asked.length = 0;
  await page.waitForTimeout(10_000);
  // One look at the setup and one reading of the computer at most. Every part of the page asking by itself made 11.
  expect(asked.length).toBeLessThanOrEqual(4);
});
