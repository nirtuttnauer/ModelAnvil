import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';
// What a real training of a very small model measured (6 layers, 300 steps on a processor), with fewer of its layer rows.
import insideRun from './inside-run.json';
// Another such training (500 steps), on invented customer messages. One kind asks for a code nobody could guess.
import mapRun from './example-map-run.json';

const runId = '30000000-0000-4000-8000-000000000004';
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Training progress',
  parameters: { demoRoute: `#training?tab=current-run&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const original = (mlResponses['/api/v1/training-runs/'] as Record<string, unknown>[]).find(run => run.run_id === runId)!;
    let reads = 0;
    const state = context.parameters.progressState;
    const started = Date.now() - 60000;
    context.msw.use(
      ...(state === 'inside' ? [http.get('/api/v1/training-runs/:id/inside/', () => HttpResponse.json(insideRun))] : []),
      ...(state === 'map' ? [http.get('/api/v1/training-runs/:id/inside/', () => HttpResponse.json(mapRun.inside)), http.get('/api/v1/training-runs/:id/inside/examples/', () => HttpResponse.json(mapRun.examples))] : []),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
      http.get('/api/v1/training-runs/', () => {
        reads++;
        if (state === 'interrupted' && reads === 2) return HttpResponse.json({ detail: 'Demo connection interrupted' }, { status: 503 });
        const step = state === 'live' ? Math.min(80, 20 + 10 * (reads - 1)) : ['completed', 'small-loss', 'smarter', 'inside', 'map'].includes(state) ? 80 : state === 'queued' ? 0 : 20;
        const pending = state === 'queued', stopped = state === 'failed' || state === 'cancelled';
        const status = step === 80 ? 'completed' : pending ? 'pending' : stopped ? state : 'running';
        const metrics = state === 'missing' ? [] : Array.from({ length: Math.floor(step / 10) }, (_, i) => ({
          step: (i + 1) * 10, loss: 3 / (i + 1), validation_loss: 3.4 / (i + 1),
          measured_at: new Date(Date.now() - (step - (i + 1) * 10) * 300).toISOString(),
          engine_wall_seconds: 3, updates_since_checkpoint: 10,
        }));
        return HttpResponse.json({ results: [{ ...original, runtime: { execution_mode: state === 'synthetic' ? 'simulation' : 'worker' },
          status, current_step: step, progress_step: pending || stopped || step === 80 ? step : step + 2, total_steps: 80,
          latest_loss: metrics.at(-1)?.loss ?? null, metrics_log: metrics, started_at: pending ? null : new Date(started).toISOString(),
          completed_at: stopped || status === 'completed' ? new Date().toISOString() : null,
          output_model_version: state === 'smarter' ? 2 : null, output_model_version_uuid: state === 'smarter' ? '20000000-0000-4000-8000-0000000000aa' : null,
          quality_summary: state === 'small-loss' ? { selected_step: 80, baseline_loss: 3.838, validation_loss: 0.0003534, validation_examples: 6 }
            : state === 'smarter' ? { selected_step: 70, baseline_loss: 2.418, validation_loss: 1.502, validation_examples: 240 } : null,
          checkpoints: metrics.map(row => ({ checkpoint_id: `demo-${row.step}`, step: row.step, is_valid: true, state_digest: 'd'.repeat(64) })) }], next: null });
      }),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;
const check = (text: string): Story['play'] => async ({ canvasElement }) => {
  const card = within(await within(canvasElement).findByRole('region', { name: 'Live training progress' }));
  // The card renders in stages; retry instead of sampling one instant.
  await waitFor(() => expect(card.getByText(text, { exact: true })).toBeVisible());
  canvasElement.dataset.demoVerified = 'passed';
};
export const LiveRun: Story = {
  parameters: { progressState: 'live' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const card = within(await canvas.findByRole('region', { name: 'Live training progress' }));
    await expect(card.getByText('27% complete')).toBeVisible();
    await expect(card.getByText(/^About /)).toBeVisible();
    await expect(canvas.getByRole('button', { name: /^Validation loss$/ })).toBeVisible();
    await waitFor(() => expect(card.getByText('40% complete')).toBeVisible(), { timeout: 7000 });
    await expect(card.getByText('30 steps saved in checkpoints. · 2 additional steps reported by the worker')).toBeVisible();
    await expect(canvas.getByRole('button', { name: /^Training loss: Committed step 30,/ })).toBeVisible();
    await userEvent.click(canvas.getByRole('button', { name: /^Validation loss$/ }));
    await expect(canvas.queryByRole('button', { name: /^Validation loss: Committed step 30,/ })).not.toBeInTheDocument();
    await userEvent.click(canvas.getByRole('button', { name: /^Validation loss$/ }));
    await expect(canvas.getByRole('button', { name: /^Validation loss: Committed step 30,/ })).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
export const Queued: Story = { parameters: { progressState: 'queued' }, play: check('Waiting to start') };
export const MissingMetrics: Story = { parameters: { progressState: 'missing' }, play: check('Waiting for measured step timings') };
export const Completed: Story = { parameters: { progressState: 'completed' }, play: check('Finished') };
export const SmallValidationLoss: Story = { parameters: { progressState: 'small-loss' }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  // The before/after reveal keeps tiny losses readable instead of rounding them to zero.
  await waitFor(async () => expect(await canvas.findByText('3.838')).toBeVisible());
  await expect(canvas.getByText('0.0003534')).toBeVisible();
  await expect(canvas.getByText('100% lower loss')).toBeVisible();
  canvasElement.dataset.demoVerified = 'passed';
} };
/** A trained model that lowered its loss: the "your model learned your examples" reveal. */
export const Smarter: Story = { parameters: { progressState: 'smarter' }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  await waitFor(async () => expect(await canvas.findByText('Your model learned your examples')).toBeVisible());
  await expect(canvas.getByText('38% lower loss')).toBeVisible();
  canvasElement.dataset.demoVerified = 'passed';
} };
/** What the run measured inside the model: the landscape with the gradient, the way down it, and the layers. */
export const InsideTheModel: Story = { parameters: { progressState: 'inside' }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  await waitFor(async () => expect(await canvas.findByText('It is learning something that holds for new examples too.')).toBeVisible());
  await expect(canvas.getByRole('img', { name: /^Landscape of the error around the model/ })).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'From above' }));
  await expect(canvas.getByRole('button', { name: 'From the side' })).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'Movement' }));
  await expect(canvas.getByText(/^How far the step moved each layer/)).toBeVisible();
  canvasElement.dataset.demoVerified = 'passed';
} };
/** The person's examples as the model sees them, with the one group it cannot learn. */
export const HowItSeesYourExamples: Story = { parameters: { progressState: 'map' }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  await waitFor(async () => expect(await canvas.findByRole('img', { name: /^Map of 74 examples/ })).toBeVisible());
  await userEvent.click(canvas.getByRole('button', { name: 'Show them' }));
  await expect(canvas.getByRole('button', { name: 'Show all' })).toBeVisible();
  await userEvent.click(await canvas.findByRole('button', { name: /^Send me the pickup code for the garden chair, box 3\./ }));
  await expect(canvas.getByText('Answer:')).toBeVisible();
  canvasElement.dataset.demoVerified = 'passed';
} };
export const Failed: Story = { parameters: { progressState: 'failed' }, play: check('Run stopped') };
export const Cancelled: Story = { parameters: { progressState: 'cancelled' }, play: check('Run stopped') };
export const Synthetic: Story = { parameters: { progressState: 'synthetic' }, play: check('Unavailable for synthetic runs') };
export const InterruptedThenRecovered: Story = {
  parameters: { progressState: 'interrupted' },
  play: async ({ canvasElement }) => {
    const card = within(await within(canvasElement).findByRole('region', { name: 'Live training progress' }));
    await waitFor(() => expect(card.getByText('Updates interrupted')).toBeVisible(), { timeout: 7000 });
    await expect(card.getByText('Waiting for a fresh update')).toBeVisible();
    await expect(card.getByText('27% complete')).toBeVisible();
    await userEvent.click(card.getByRole('button', { name: 'Refresh progress' }));
    await waitFor(() => expect(card.queryByRole('alert')).not.toBeInTheDocument());
    await expect(card.getByText(/^About /)).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
export const Dark: Story = { parameters: { progressState: 'steady', demoTheme: 'dark' }, play: check('27% complete') };
export const Preview: Story = { parameters: { progressState: 'live' }, play: check('27% complete') };
