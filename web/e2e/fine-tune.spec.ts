import { expect, fixture, openPage, signUp, stubManagedTraining, test, uniqueEmail } from './fixtures';

// GPU training is stubbed (see stubManagedTraining): the browser sees a ready
// accelerator. File inspection, column mapping and validation use the real API.
// The token-limit preview needs the pinned SmolLM2 tokenizer, so it is stubbed too.
test('guided fine-tune inspects, validates and previews a training file', async ({ page }) => {
  await stubManagedTraining(page);
  await page.route('**/api/v1/fine-tuning/preview/', route => route.fulfill({ json: {
    row_count: 24, source_group_count: 24, split_counts: { train: 20, validation: 2, test: 2 }, recipe_digest: 'stub',
    examples: [[{ role: 'user', text: 'How do I reset password number 0?' }, { role: 'assistant', text: 'Open Settings and choose Reset password (0).' }]],
    warnings: [], dropped_count: 0, objectives: ['assistant responses'],
  } }));
  await signUp(page, { name: 'Tune Tester', email: uniqueEmail(), password: 'fine-tune-me-123' });
  await openPage(page, 'training', 'Fine-tune');

  const wizard = page.getByRole('region', { name: 'Guided fine-tuning' });
  await expect(wizard.getByText('Ready', { exact: true })).toBeVisible();
  await wizard.getByRole('button', { name: 'Use this model' }).click();

  await expect(wizard.getByRole('heading', { level: 2 })).not.toHaveText('Choose your pretrained model');
  await wizard.getByLabel('Name for these examples').fill('Password help');
  await wizard.getByLabel('Training file').setInputFiles(fixture('support-answers.jsonl'));
  // Real inspection: column mapping and row validation come from the API.
  await expect(wizard.getByText('All 24 rows checked.', { exact: false })).toBeVisible({ timeout: 20_000 });
  const preview = wizard.getByRole('button', { name: 'Preview dataset' });
  await expect(preview).toBeEnabled({ timeout: 20_000 });
  await preview.click();
  await expect(wizard.getByRole('heading', { name: '24 examples ready' })).toBeVisible();
  await expect(wizard.getByText('Open Settings and choose Reset password (0).').first()).toBeVisible();
  await expect(wizard.getByRole('button', { name: 'Use this dataset' })).toBeEnabled();
});

test('without the managed service the model step explains why it cannot train', async ({ page }) => {
  await signUp(page, { name: 'Offline Tester', email: uniqueEmail(), password: 'no-gpu-here-123' });
  await openPage(page, 'training', 'Fine-tune');
  const wizard = page.getByRole('region', { name: 'Guided fine-tuning' });
  await expect(wizard.getByText('Not available')).toBeVisible();
  await expect(wizard.getByText(/Local training is offline/)).toBeVisible();
  await expect(wizard.getByRole('button', { name: 'Use this model' })).toBeDisabled();
});
