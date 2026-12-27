import { readFile } from 'node:fs/promises';
import { expect, signUp, test, uniqueEmail } from './fixtures';

test('the bundled campaign exports all reviewed examples from a fresh workspace', async ({ page }, info) => {
  const modelCalls: string[] = [];
  page.on('request', request => {
    if (/\/fine-tuning\/setup\/|\/inference\/downloads\//.test(request.url())) modelCalls.push(request.url());
  });
  await signUp(page, { name: 'Sample Labeler', email: uniqueEmail(), password: 'synthetic-label-test-123' });
  const entry = page.getByRole('button', { name: 'Open labeling' });
  await expect(entry).toBeVisible();
  await entry.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath('sample-entry.png') });
  await entry.click();
  const [created] = await Promise.all([
    page.waitForResponse(response => response.url().endsWith('/labeling-campaigns/sample/') && response.request().method() === 'POST'),
    page.getByRole('button', { name: 'Try sample campaign' }).click(),
  ]);
  expect(created.status()).toBe(201);
  const labels = ['billing', 'bug', 'feature_request'];
  for (let i = 0; i < 12; i++) {
    await page.locator(`input[type="radio"][value="${labels[i % labels.length]}"]`).check();
    await page.getByRole('button', { name: 'Save label & next' }).click();
    await expect(page.getByText(`${i + 1} / 12 reviewed`, { exact: true }).first()).toBeVisible();
  }
  await page.getByRole('button', { name: 'Close batch & freeze snapshot' }).click();
  const exportButton = page.getByRole('button', { name: 'Export labels JSON' });
  const [download] = await Promise.all([page.waitForEvent('download'), exportButton.click()]);
  const path = info.outputPath('labels.json');
  await download.saveAs(path);
  const result = JSON.parse(await readFile(path, 'utf8'));
  expect(result.item_count).toBe(12);
  expect(new Set(result.items.map((item: { sample_ref: string }) => item.sample_ref)).size).toBe(12);
  expect(result.items.map((item: { human_label: { label: string } }) => item.human_label.label).sort()).toEqual(labels.flatMap(label => Array(4).fill(label)).sort());
  expect(modelCalls).toEqual([]);
});
