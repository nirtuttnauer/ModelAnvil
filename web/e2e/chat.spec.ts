import { ECHO_PROVIDER, expect, openPage, test, unique } from './fixtures';

// Chat runs in the bootstrap workspace, where e2e_server.py installs two fake
// OpenAI-compatible providers. Replies are deterministic: "Echo: <prompt>".
test.describe('Playground chat', () => {
  test.beforeEach(async ({ devPage: page }) => {
    await openPage(page, 'chat', 'Playground');
    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: ECHO_PROVIDER });
  });

  test('send a message, stream the reply and keep the conversation', async ({ devPage: page }) => {
    const prompt = `How do I reset my password? ${unique('q')}`;
    await page.getByRole('textbox', { name: 'Message' }).fill(prompt);
    await page.getByRole('button', { name: 'Send message' }).click();

    const transcript = page.getByRole('log', { name: 'Conversation' });
    await expect(transcript.getByText(prompt, { exact: true })).toBeVisible();
    await expect(transcript.getByText(`Echo: ${prompt}`)).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'Message' })).toHaveValue('');

    // A follow-up turn in the same conversation.
    await page.getByRole('textbox', { name: 'Message' }).fill('And then?');
    await page.getByRole('textbox', { name: 'Message' }).press('Enter');
    await expect(transcript.getByText('Echo: And then?')).toBeVisible();

    // The conversation is saved and comes back after a reload.
    await page.reload();
    await expect(page.getByRole('heading', { level: 1, name: 'Playground' })).toBeVisible();
    await page.locator('summary', { hasText: 'Saved conversations' }).click();
    const saved = page.getByRole('combobox', { name: 'Saved conversation' });
    const title = await saved.locator('option', { hasText: prompt.slice(0, 24) }).first().innerText();
    await saved.selectOption({ label: title });
    await expect(page.getByRole('log', { name: 'Conversation' }).getByText(`Echo: ${prompt}`)).toBeVisible();
  });

  test('blind comparison of two models records a preference', async ({ devPage: page }) => {
    await page.getByText('Generation settings').click();
    await page.getByLabel('Compare with').selectOption({ label: 'E2E second provider' });
    const prompt = `Compare me ${unique('c')}`;
    await page.getByRole('textbox', { name: 'Message' }).fill(prompt);
    await page.getByRole('button', { name: 'Send message' }).click();

    const saved = page.getByRole('region', { name: 'Saved model comparison' });
    await expect(saved).toBeVisible({ timeout: 20_000 });
    await expect(saved.getByText(`Echo: ${prompt}`)).toBeVisible();
    await expect(saved.getByText(`Second: ${prompt}`)).toBeVisible();
    await saved.getByRole('button', { name: 'Prefer A' }).click();
    await expect(saved.getByText('Recorded preference: A.')).toBeVisible();
  });
});
