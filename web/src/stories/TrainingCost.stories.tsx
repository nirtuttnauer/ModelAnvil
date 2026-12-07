import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';

const runId = '30000000-0000-4000-8000-000000000001', liveId = '30000000-0000-4000-8000-000000000004';
const base = { running: false, wall_seconds: 2460, engine_seconds: 1985, training_pairs: 182400, tokens_per_second: 91.9, seconds_per_step: 49.2 };
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Training time and cost',
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const priced = context.parameters.priced === true;
    const runs = (mlResponses['/api/v1/training-runs/'] as Record<string, unknown>[]).map(run => run.run_id === runId
      ? { ...run, economics: { ...base, price: null, cost: null, currency: null, cost_note: 'Set a price per hour for this worker pool to see cost.' } }
      : run.run_id === liveId ? { ...run, started_at: new Date(Date.now() - 1200000).toISOString(),
        metrics_log: (run.metrics_log as Record<string, unknown>[]).map((row, i) => ({ ...row, measured_at: new Date(Date.now() - (5 - i) * 20000).toISOString(), engine_wall_seconds: 20, updates_since_checkpoint: 5 })),
        economics: { ...base, running: true, wall_seconds: 1200, seconds_per_step: 48, price: priced ? { price_per_hour: 1.2, currency: 'USD', effective_from: '2000-01-01T00:00:00Z', revision: 'r' } : null, cost: 0.4, currency: 'USD', cost_note: '' } } : run);
    context.msw.use(
      http.get('/api/v1/training-runs/', () => HttpResponse.json({ results: runs, next: null })),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
      http.post('/api/v1/compute-prices/', async ({ request }) => {
        const body = await request.json() as { pool: number; price_per_hour: string; currency: string };
        return HttpResponse.json({ pool: body.pool, pool_name: 'Research', price: { price_per_hour: Number(body.price_per_hour), currency: body.currency, effective_from: '2000-01-01T00:00:00Z', revision: 'r' } }, { status: 201 });
      }),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

export const SetPrice: Story = {
  parameters: { demoRoute: `#training?tab=history&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const card = within(await canvas.findByRole('region', { name: 'Time and cost' }));
    await expect(card.getByText('41m')).toBeVisible();
    await userEvent.type(card.getByLabelText('Price per hour for this worker pool'), '1.20');
    await userEvent.click(card.getByRole('button', { name: 'Save price' }));
    await expect(await card.findByText(/\$0\.82/)).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const LiveCost: Story = {
  parameters: { priced: true, demoRoute: `#training?tab=current-run&run=${liveId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await expect((await canvas.findAllByText('Cost so far'))[0]).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const NeedsPrice: Story = {
  parameters: { demoRoute: `#training?tab=history&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await expect(await canvas.findByLabelText('Price per hour for this worker pool')).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
