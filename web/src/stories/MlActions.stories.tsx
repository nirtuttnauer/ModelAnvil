import type { StoryObj } from '@storybook/react-vite';
import { expect, within, userEvent, waitFor } from 'storybook/test';
import screenMeta from './Screens.stories';
import { demoRequests } from './demo-network';
import { http, HttpResponse } from 'msw';

const meta = { ...screenMeta, title: 'ModelAnvil/Actions/ML' };
export default meta;
type Story = StoryObj<typeof meta>;

export const InitializeCpuBase: Story = {
  name: 'Initialize CPU base',
  parameters: { demoRoute: '#models', demoHeading: 'Models', demoApiPath: '/api/v1/models/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByText('Advanced', { selector: 'summary' }));
    const open = canvas.getByRole('button', { name: 'Initialize CPU base' });
    await waitFor(() => expect(open).toBeEnabled());
    await userEvent.click(open);
    await userEvent.type(canvas.getByLabelText('CPU base model name'), 'Storybook CPU base');
    await userEvent.click(canvas.getByRole('button', { name: 'Create pinned CPU base' }));
    await waitFor(async () => expect(await canvas.findByText('Demo CPU base “Storybook CPU base” registered in this Storybook session.')).toBeVisible());
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Storybook CPU base' })).toBeVisible());
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const ExecuteEvaluation: Story = {
  name: 'Execute evaluation',
  parameters: { demoRoute: '#evaluation', demoHeading: 'Evaluate', demoApiPath: '/api/v1/evaluation-runs/' },
  beforeEach(context: Parameters<typeof screenMeta.beforeEach>[0]) {
    screenMeta.beforeEach(context);
    // The recorded workspace has only a training-steps budget; evaluation needs an evaluation-cases one.
    context.msw.use(http.get('/api/v1/budget-policies/', () => HttpResponse.json({ count: 1, next: null, previous: null, results: [{
      policy_id: '51000000-0000-4000-8000-000000000001', name: 'Local evaluation cases', enabled: true, unit: 'evaluation_cases',
      currency: '', limit_amount: '200', period: 'lifetime', stop_behavior: 'stop',
    }] })));
  },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const selector = await canvas.findByLabelText('Evaluation run to visualize');
    await waitFor(() => expect(within(selector).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(selector, '30000000-0000-4000-8000-000000000007');
    await userEvent.clear(canvas.getByLabelText('Maximum generated tokens'));
    await userEvent.type(canvas.getByLabelText('Maximum generated tokens'), '4');
    await userEvent.selectOptions(canvas.getByLabelText('Evaluation worker pool'), '1');
    await userEvent.selectOptions(canvas.getByLabelText('Evaluation case budget'), '51000000-0000-4000-8000-000000000001');
    await userEvent.click(canvas.getByRole('button', { name: 'Queue CPU evaluation' }));
    // The replay notice lands after a few seconds of timer-driven work; waitFor does not
    // observe it here, so poll with real timers.
    for (let attempt = 0; attempt < 30 && !canvas.queryByText('Preview evaluation completed by replaying recorded results.'); attempt += 1) {
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    expect(canvas.queryByText('Preview evaluation completed by replaying recorded results.')).not.toBeNull();
    await waitFor(() => expect(canvas.getAllByRole('row').length).toBeGreaterThan(1));
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const GuidedClassificationComparison: Story = {
  name: 'Review and run a guided classification comparison',
  parameters: { demoRoute: '#evaluation?training_run=30000000-0000-4000-8000-000000000001', demoHeading: 'Evaluate', demoApiPath: '/api/v1/evaluation-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const prepare = await canvas.findByRole('button', { name: 'Prepare comparison' });
    await waitFor(() => expect(prepare).toBeEnabled());
    await userEvent.click(prepare);
    await waitFor(async () => expect(await canvas.findByText(/^smollm2-gpu-sft-/)).toBeVisible());
    await userEvent.click(canvas.getByRole('button', { name: 'Run comparison' }));
    await waitFor(async () => expect(await canvas.findByText('5 improved · 0 regressed · 4 unchanged cases.')).toBeVisible());
    // A completed comparison of a trained candidate against a distinct baseline is eligible
    // for a decision, so both actions are enabled.
    await expect(canvas.getByRole('button', { name: 'Record accept decision' })).toBeEnabled();
    await expect(canvas.getByRole('button', { name: 'Record reject decision' })).toBeEnabled();
    await expect(demoRequests.filter(request => request.path.endsWith('/execute/'))[0]?.body).toMatchObject({ profile: 'guided-native', max_tokens: 32 });
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const GuidedExistingSuite: Story = {
  name: 'Use an existing protected classification suite',
  parameters: { demoRoute: '#evaluation?training_run=30000000-0000-4000-8000-000000000001', demoHeading: 'Evaluate', demoApiPath: '/api/v1/evaluation-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const register = await canvas.findByRole('button', { name: 'Register evaluation suite' });
    await waitFor(() => expect(register).toBeEnabled());
    await userEvent.click(register);
    await userEvent.type(canvas.getByLabelText('Suite name'), 'Protected classification checks');
    await userEvent.click(canvas.getByRole('button', { name: 'Pin evaluation suite' }));
    const suite = await canvas.findByRole('option', { name: 'Protected classification checks · r1 · 1 case' });
    const suiteVersion = (suite as HTMLOptionElement).value;
    await userEvent.selectOptions(canvas.getByLabelText('Protected comparison examples'), suiteVersion);
    await waitFor(() => expect(window.location.hash).toContain(`suite_version=${suiteVersion}`));
    await userEvent.click(canvas.getByRole('button', { name: 'Prepare comparison' }));
    await waitFor(async () => expect(await canvas.findByText('1 · Protected classification checks · r1')).toBeVisible());
    await expect(demoRequests.find(request => request.path.endsWith('/prepare-evaluation/'))?.body).toEqual({ suite_version: suiteVersion });
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const RegisterEvaluationSuite: Story = {
  name: 'Register evaluation suite',
  parameters: { demoRoute: '#evaluation', demoHeading: 'Evaluate', demoApiPath: '/api/v1/evaluation-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const register = await canvas.findByRole('button', { name: 'Register evaluation suite' });
    await waitFor(() => expect(register).toBeEnabled());
    await userEvent.click(register);
    await userEvent.type(canvas.getByLabelText('Suite name'), 'Storybook checks');
    await userEvent.click(canvas.getByRole('button', { name: 'Pin evaluation suite' }));
    await waitFor(async () => expect(await canvas.findByText('Suite r1 pinned as protected evaluation with 1 source group.')).toBeVisible());
    await expect(canvas.getByLabelText('Evaluation suite version')).toHaveValue('3');
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const ExecuteAlignment: Story = {
  name: 'Execute CPU alignment',
  parameters: { demoRoute: '#alignment', demoHeading: 'Alignment', demoApiPath: '/api/v1/alignment-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const selector = await canvas.findByLabelText('Alignment run to visualize');
    await waitFor(() => expect(within(selector).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(selector, '30000000-0000-4000-8000-000000000010');
    await userEvent.click(canvas.getByRole('button', { name: 'Execute CPU alignment' }));
    await waitFor(async () => expect(await canvas.findByText(/Preview alignment completed by replaying recorded steps\./i)).toBeVisible());
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Recorded optimizer history' })).toBeVisible());
    await waitFor(() => expect(canvas.getByText(/Candidate: Library policy assistant/)).toBeVisible());
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const CancelAlignment: Story = {
  name: 'Cancel alignment',
  parameters: { demoRoute: '#alignment', demoHeading: 'Alignment', demoApiPath: '/api/v1/alignment-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const selector = await canvas.findByLabelText('Alignment run to visualize');
    await waitFor(() => expect(within(selector).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(selector, '30000000-0000-4000-8000-000000000008');
    await userEvent.click(canvas.getByRole('button', { name: 'Cancel alignment' }));
    await waitFor(async () => expect(await canvas.findByText('Preview alignment cancelled. Nothing was trained.')).toBeVisible());
    await expect(canvas.getByRole('progressbar', { name: 'Alignment committed steps' })).toHaveAttribute('value', '2');
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const RegisterPreferencePairs: Story = {
  name: 'Register preference pairs',
  parameters: { demoRoute: '#alignment', demoHeading: 'Alignment', demoApiPath: '/api/v1/alignment-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const registration = await canvas.findByRole('button', { name: 'Register preference pairs' });
    await waitFor(() => expect(registration).toBeEnabled());
    await userEvent.click(registration);
    await userEvent.type(canvas.getByLabelText('Preference artifact name'), 'Storybook preferences');
    await userEvent.click(canvas.getByRole('button', { name: 'Add preference pair' }));
    const pair = within(canvas.getByRole('group', { name: 'Preference pair 1' }));
    await userEvent.type(pair.getByLabelText('Prompt'), 'Say a');
    await userEvent.type(pair.getByLabelText('Preferred response'), 'a');
    await userEvent.type(pair.getByLabelText('Rejected response'), 'b');
    await userEvent.click(canvas.getByRole('button', { name: 'Commit preference artifact' }));
    await waitFor(async () => expect(await canvas.findByText('Preference artifact “Storybook preferences” committed. Select separate training and held-out inputs.')).toBeVisible());
    await userEvent.click(canvas.getByRole('button', { name: 'New alignment plan' }));
    await expect(within(canvas.getByLabelText('Training preference artifact')).getByRole('option', { name: /Storybook preferences/ })).toBeInTheDocument();
    await expect(demoRequests.filter(r => r.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
  },
};
