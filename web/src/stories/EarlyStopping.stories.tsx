import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';

const runId = '30000000-0000-4000-8000-000000000001';
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Stop training early',
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const runs = (mlResponses['/api/v1/training-runs/'] as Record<string, unknown>[]).map(run => run.run_id === runId ? { ...run,
      current_step: 600, total_steps: 1500, quality_summary: { selected_step: 375, baseline_loss: 2.871, validation_loss: 1.235, validation_examples: 120 },
      runtime: { execution_mode: 'worker', early_stop: { policy: 'validation_loss_patience_v1', stopped_at_step: 600, planned_steps: 1500, best_step: 375,
        best_validation_loss: 1.23456, evaluations_without_improvement: 2, steps_saved: 900 } } } : run);
    context.msw.use(
      http.get('/api/v1/training-runs/', () => HttpResponse.json({ results: runs, next: null })),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: (mlResponses['/api/v1/dataset-revisions/'] as any[]).map(revision => revision.id === 1 ? { ...revision, metadata: { ...revision.metadata, split_counts: { ...(revision.metadata?.split_counts || {}), validation: 5 } } } : revision), next: null })),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

export const TurnOn: Story = {
  parameters: { demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByRole('button', { name: 'Advanced settings' }));
    const base = canvas.getByLabelText('Base model version', { exact: true });
    await waitFor(() => expect(within(base).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(base, '1');
    const dataset = canvas.getByLabelText('Dataset version', { exact: true });
    await waitFor(() => expect(within(dataset).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(dataset, '1');
    const toggle = await canvas.findByRole('checkbox', { name: /Stop early when it stops improving/ });
    await waitFor(() => expect(toggle).toBeEnabled());
    await userEvent.click(toggle);
    await expect(canvas.getByLabelText('Stop')).toHaveValue('2');
    await expect(canvas.getByText(/Checks validation loss every \d+ steps/)).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const StoppedRun: Story = {
  parameters: { demoRoute: `#training?tab=history&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await expect(await canvas.findByText(/Stopped early at step 600 of 1500 \(60% of steps saved\)/)).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
