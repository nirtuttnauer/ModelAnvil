import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, waitFor, within } from 'storybook/test';
import { BuildProgress } from '../components/models/BuildProgress';
import type { BuildDetail, BuildVerdict, ScoreRange, SentCalls } from '../api/model-builds';
import '../design-system/index.css';

/** Synthetic blind tests, one for each outcome of the shared rule. The counts, ranges and p-values are what the server returns for them. */
const TESTS: Record<BuildVerdict, { trained: number; base: number; cases: number; wins: number; losses: number; p: number; ranges: [ScoreRange, ScoreRange] }> = {
  better: { trained: 28, base: 19, cases: 30, wins: 10, losses: 1, p: 0.0117, ranges: [{ lower: 0.787, upper: 0.982 }, { lower: 0.455, upper: 0.781 }] },
  worse: { trained: 12, base: 22, cases: 30, wins: 1, losses: 11, p: 0.0063, ranges: [{ lower: 0.246, upper: 0.577 }, { lower: 0.556, upper: 0.858 }] },
  no_clear_difference: { trained: 23, base: 20, cases: 30, wins: 5, losses: 2, p: 0.4531, ranges: [{ lower: 0.591, upper: 0.882 }, { lower: 0.488, upper: 0.808 }] },
  too_few_cases: { trained: 9, base: 4, cases: 9, wins: 5, losses: 0, p: 0.0625, ranges: [{ lower: 0.701, upper: 1 }, { lower: 0.189, upper: 0.733 }] },
};
const STEPS = [['test', 'Write the blind test'], ['approve', 'Approve test cases'], ['write', 'Write training examples'], ['train', 'Train'], ['evaluate', 'Score against the base model'], ['package', 'Package'], ['deploy', 'Deploy']];

function build(outcome: BuildVerdict, author: 'teacher' | 'unknown' = 'teacher'): BuildDetail {
  const { trained, base, cases, wins, losses, p, ranges } = TESTS[outcome], deployed = outcome === 'better';
  const at = '2026-12-27T08:00:00Z';
  const evaluation = { outcome, cases, trained_passed: trained, base_passed: base, wins, losses, p_value: p, trained_score: trained / cases, base_score: base / cases,
    trained_range: ranges[0], base_range: ranges[1], test_author: author, test_authors: author === 'teacher' ? { teacher: cases, person: 0 } : null };
  return {
    build_id: 'b0000000-0000-4000-8000-000000000001', name: 'support-tickets', model: { id: 'm0000000-0000-4000-8000-000000000001', name: 'support-tickets', version: 1 }, status: 'completed', step: 'deploy', review: 'me', deploy_policy: 'if_better', error: '',
    created_at: at, started_at: at, finished_at: '2026-12-27T08:41:00Z', approved_at: at, approved_by: outcome === 'better' ? { name: 'Rina Levi', agent: '' } : outcome === 'worse' ? { name: 'Rina Levi', agent: 'Desk Agent' } : {}, training_run: 'r1', dataset_revision: 7, written: 78, kept: 78, worked_seconds: 2410, waited_seconds: 50, teacher_model: 'demo-teacher',
    steps: STEPS.map(([id, title]) => ({ id, title, state: id === 'package' || (id === 'deploy' && !deployed) ? 'skipped' : 'done', note: '', started_at: at, finished_at: at })),
    spec: { name: 'support-tickets', description: 'Sort support tickets into billing, access and technical.', task: 'classification', labels: ['billing', 'access', 'technical'], language: 'English',
      parameters: 135e6, device: 'laptop', latency_ms: null, metric: 'label', examples: 48, test_cases: 30 },
    test_cases: [], verdict: outcome, evaluation, deployment: deployed ? 'support-tickets' : null,
    result: { evaluation, deployment: deployed ? 'support-tickets' : undefined, cases: [
      { id: 'c1', input: 'I was charged twice this month.', expected: 'billing', target: 'billing', base_answer: 'billing', trained_answer: 'billing', base_passed: true, trained_passed: true },
      { id: 'c2', input: 'The reset link never arrives.', expected: 'access', target: 'access', base_answer: 'technical', trained_answer: 'access', base_passed: false, trained_passed: true },
    ] },
  };
}

const testCases = (checked: number): BuildDetail['test_cases'] => Array.from({ length: 30 }, (_, index) => ({ id: `c${index + 1}`, input: `Test message ${index + 1}: I was charged twice.`, expected: 'billing', target: 'billing', author: 'teacher',
  ...(index < checked ? { checked: { by: 'Rina Levi', at: '2026-12-27T08:10:00Z' } } : {}) }));
function heldBetter(): BuildDetail {
  const done = build('better'), evaluation = { ...done.evaluation!, trained_passed: 20, base_passed: 9, wins: 13, losses: 2, p_value: 0.0074, trained_score: 20 / 30, base_score: 9 / 30, trained_range: { lower: 0.488, upper: 0.808 }, base_range: { lower: 0.167, upper: 0.479 } };
  return { ...done, deploy_policy: 'never', deployment: null, evaluation, result: { ...done.result, evaluation, deployment: undefined }, test_cases: testCases(4),
    test_version: { id: 't0000000-0000-4000-8000-000000000001', name: 'support-tickets', version: 1, used: 1, add_fresh_cases: false, approved_at: done.approved_at!, approved_by: { name: 'Rina Levi', agent: '' } } as BuildDetail['test_version'] };
}
const sent: unknown[] = [];

const meta = {
  title: 'ModelAnvil/Actions/Build outcomes', component: BuildProgress, args: { token: 'demo', buildId: 'b0000000-0000-4000-8000-000000000001' },
  decorators: [Story => <main style={{ maxWidth: 860, padding: 16 }}><h1 className="visually-hidden">Build</h1><h2 className="visually-hidden">Outcome</h2><Story /></main>],
} satisfies Meta<typeof BuildProgress>;
export default meta;
type Story = StoryObj<typeof meta>;

/** Nothing but the case table may scroll sideways, at any width. */
async function fits(root: HTMLElement) {
  for (const box of root.querySelectorAll<HTMLElement>('.build-scorecard, .blind-outcome, .blind-scores, .build-anyway')) await expect(box.scrollWidth).toBeLessThanOrEqual(box.clientWidth + 1);
}

export const Better: Story = { args: { initial: build('better') }, play: async ({ canvas, canvasElement }) => {
  await expect(canvas.getByText('Better than the base model')).toBeVisible();
  await expect(canvas.getByText('28 of 30 right')).toBeVisible();
  await expect(canvas.getByText(/40\smin of work/)).toBeVisible();
  await expect(canvas.getByText('Likely between 79% and 98%')).toBeVisible();
  await expect(canvas.getByText(/measures agreement with the teacher/)).toBeVisible();
  await expect(canvas.getByText(/^Test approved by Rina Levi, /)).toBeVisible();
  await expect(canvas.queryByRole('button', { name: 'Use it anyway' })).toBeNull();
  await fits(canvasElement);
} };
/** 20 of 30 is better than a base model with 9, and may still be too little: the person decides, with the score in view. */
export const BetterWaitsForYou: Story = { args: { initial: heldBetter() }, beforeEach({ msw }) {
  sent.length = 0;
  msw.use(http.post('/api/v1/model-builds/:id/deploy/', async ({ request }) => {
    sent.push(await request.json());
    return HttpResponse.json({ ...heldBetter(), deployment: 'support-tickets', result: { ...heldBetter().result, deployment: 'support-tickets', used_anyway: 'better' } });
  }));
}, play: async ({ canvas, canvasElement }) => {
  await expect(canvas.getByText(/^Not live yet\./)).toBeVisible();
  await expect(canvas.getByText(/4 of 30 cases were checked by a person/)).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'Use this model' }));
  const ask = within(canvas.getByRole('group', { name: 'Use this model' }));
  await expect(ask.getByText('Blind test result: Better than the base model. It got 20 of 30 right, the base model 9.')).toBeVisible();
  await expect(sent).toEqual([]);
  await fits(canvasElement);
  await userEvent.click(ask.getByRole('button', { name: 'Use this model' }));
  await waitFor(() => expect(sent).toEqual([{ outcome: 'better' }]));
  await expect(await canvas.findByText(/Live as "support-tickets"/)).toBeVisible();
} };
/** Approving a test nobody read is allowed, and says what it means for the score. */
const unread = (checked: number): BuildDetail => ({ ...build('better'), status: 'waiting', step: 'approve', finished_at: null, approved_at: null, approved_by: {}, verdict: null, evaluation: null, deployment: null, result: {}, test_cases: testCases(checked) });
const showsUnread = (checked: number, play: Story['play']): Story => ({ args: { initial: unread(checked) }, beforeEach({ msw }) { msw.use(http.get('/api/v1/model-builds/:id/', () => HttpResponse.json(unread(checked)))); }, play });
export const ApprovingUnread = showsUnread(4, async ({ canvas }) => {
  await expect(canvas.getByText(/^You checked 4 of 30 cases\./)).toBeVisible();
  await expect(canvas.getByRole('button', { name: 'Approve and train' })).toBeEnabled();
});
export const ApprovingRead = showsUnread(20, async ({ canvas }) => {
  await expect(canvas.getByRole('button', { name: 'Approve and train' })).toBeEnabled();
  await expect(canvas.queryByText(/^You checked/)).toBeNull();
});
export const Worse: Story = { args: { initial: build('worse') }, play: async ({ canvas }) => {
  await expect(canvas.getByText('Worse than the base model')).toBeVisible();
  await expect(canvas.getByText(/^Test approved by Rina Levi through the agent Desk Agent, /)).toBeVisible();
  await userEvent.click(canvas.getByText('How this was tested'));
  await expect(canvas.getByText(/The base model was given written instructions/)).toBeVisible();
} };
export const NoClearDifference: Story = { args: { initial: build('no_clear_difference') }, play: async ({ canvas }) => { await expect(canvas.getByText('No clear difference')).toBeVisible(); } };
/** A refusal is said next to the button that was pressed. */
export const DeployRefused: Story = { args: { initial: build('no_clear_difference') }, beforeEach({ msw }) {
  msw.use(http.post('/api/v1/model-builds/:id/deploy/', () => HttpResponse.json({ error: { code: 'conflict', message: 'The trained model is no longer in this project.' } }, { status: 409 })));
}, play: async ({ canvas }) => {
  await userEvent.click(canvas.getByRole('button', { name: 'Use it anyway' }));
  const ask = within(canvas.getByRole('group', { name: 'Use it anyway' }));
  await userEvent.click(ask.getByRole('button', { name: 'Use it anyway' }));
  await expect(ask.findByRole('alert')).resolves.toHaveTextContent('no longer in this project');
} };
/** A small test is never called a win, and using the model anyway names that result first. */
export const TooFewCases: Story = { args: { initial: build('too_few_cases', 'unknown') }, parameters: { viewport: { defaultViewport: 'mobile1' } }, beforeEach({ msw }) {
  sent.length = 0;
  msw.use(http.post('/api/v1/model-builds/:id/deploy/', async ({ request }) => {
    sent.push(await request.json());
    const used = build('too_few_cases', 'unknown');
    return HttpResponse.json({ ...used, deployment: used.name, result: { ...used.result, deployment: used.name, used_anyway: 'too_few_cases' } });
  }));
}, play: async ({ canvas, canvasElement }) => {
  await expect(canvas.getByText(/made before the author was saved/)).toBeVisible();
  await fits(canvasElement);
  await userEvent.click(canvas.getByRole('button', { name: 'Use it anyway' }));
  const ask = within(canvas.getByRole('group', { name: 'Use it anyway' }));
  await expect(ask.getByText('Blind test result: Too few cases to tell. It got 9 of 9 right, the base model 4.')).toBeVisible();
  await expect(sent).toEqual([]);
  await userEvent.click(ask.getByRole('button', { name: 'Use it anyway' }));
  await waitFor(() => expect(sent).toEqual([{ outcome: 'too_few_cases' }]));
  await waitFor(async () => expect(await canvas.findByText(/A person chose to use it/)).toBeVisible());
} };

const ASKED = { provider: 'api.provider.example', host: 'api.provider.example', model: 'Example Writer', upstream_model: 'writer-70b', kinds: ['description', 'rules', 'labels', 'examples'] as SentCalls['kinds'],
  first_at: '2026-12-27T08:00:10Z', last_at: '2026-12-27T08:19:40Z' };
const BASE_MODEL = { name: 'HuggingFaceTB/SmolLM2-135M-Instruct', revision: '12fd25f77366fa6b3b4b768ec3050bf629380bac', host: 'huggingface.co' };
export const SentToAProvider: Story = { args: { initial: { ...build('better'), sent: { state: 'sent', downloads: [BASE_MODEL], calls: [
  { ...ASKED, purpose: 'writing', calls: 96, failed: 3, retries: 2 }, { ...ASKED, purpose: 'checking', calls: 162, failed: 0, retries: 0 }, { ...ASKED, kinds: [], purpose: 'testing', calls: 1, failed: 0, retries: 0 }] } } }, play: async ({ canvas, canvasElement }) => {
  const box = within(canvas.getByRole('region', { name: 'What left this computer' }));
  await expect(box.getByText('To write examples: 96 requests, 3 failed, 2 asked again')).toBeVisible();
  await expect(box.getByText('To check examples: 162 requests')).toBeVisible();
  await expect(box.getByText('To see that it answers before the start (none of your text): 1 request')).toBeVisible();
  await expect(box.getByText(/cannot check what api.provider.example does with it/)).toBeVisible();
  await expect(box.getByText(/Downloading it sends none of this build's text/)).toBeVisible();
  const section = canvasElement.querySelector('.build-sent')!;
  await expect(section.scrollWidth).toBeLessThanOrEqual(section.clientWidth + 1);
} };
export const NothingSent: Story = { args: { initial: { ...build('better'), sent: { state: 'nothing', calls: [], downloads: [BASE_MODEL] } } }, play: async ({ canvas }) => {
  await expect(canvas.getByText('Nothing. This build sent no text outside this computer.')).toBeVisible();
} };
/** A build from before the record existed must not look like one that sent nothing. */
export const SentNotRecorded: Story = { args: { initial: build('better') }, play: async ({ canvas }) => {
  await expect(canvas.getByText(/Not recorded\. This build started before/)).toBeVisible();
  await expect(canvas.queryByText(/^Nothing/)).toBeNull();
} };
/** A build in progress says whether the computer is kept awake, in the words that match what the server reported. */
const going = (awake: BuildDetail['awake'], extra: Partial<BuildDetail> = {}): BuildDetail => {
  const done = build('better');
  return { ...done, status: 'running', step: 'write', finished_at: null, approved_at: null, training_run: '', dataset_revision: null, written: 12, kept: 11, worked_seconds: 412, waited_seconds: 3910, verdict: null, evaluation: null, deployment: null, result: {}, awake,
    steps: done.steps.map(step => step.id === 'write' ? { ...step, state: 'running', note: '12 of 78 written, 11 kept.', finished_at: null } : { ...step, state: 'pending', started_at: null, finished_at: null }), ...extra };
};
const showsAwake = (current: BuildDetail, text: RegExp): Story => ({ args: { initial: current },
  beforeEach({ msw }) { msw.use(http.get('/api/v1/model-builds/:id/', () => HttpResponse.json(current))); },
  play: async ({ canvas }) => { await expect(canvas.getByText(text)).toBeVisible(); } });
/** Started with little room: the figures and the way out stay visible while the build is active. */
export const TightComputer: Story = { args: { initial: null }, beforeEach({ msw }) {
  const tight: BuildDetail = { ...build('better'), status: 'running', step: 'write', finished_at: null, verdict: null, evaluation: null, deployment: null, awake: 'on',
    steps: STEPS.map(([id, title]) => ({ id, title, state: id === 'write' ? 'running' : 'pending', note: id === 'write' ? '12 of 78 written, 11 kept.' : '', started_at: null, finished_at: null })),
    result: { start_warnings: ['Disk space is tight: this build needs about 10.1 GB of free disk space and 11.0 GB is free. If it runs out, the build waits until there is room.',
      'Memory is low for the teacher SmolLM2-1.7B-Instruct: it needs about 7.8 GB and 4.0 GB is free, so writing may be very slow. Close other programs, or choose a smaller or connected teacher.'] } };
  msw.use(http.get('/api/v1/model-builds/:id/', () => HttpResponse.json(tight)));
}, async play({ canvasElement }) {
  const canvas = within(canvasElement);
  await expect(await canvas.findByText(/Disk space is tight/)).toBeVisible();
  await expect(canvas.getByText(/smaller or connected teacher/)).toBeVisible();
} };

export const KeptAwake = showsAwake(going('on'), /is kept awake while the build works.*Closing the lid still puts a laptop to sleep/);
/** Working and waiting time are said apart: an hour of sleep is not an hour of work. */
export const WorkAndWaiting = showsAwake(going('on'), /7\smin of work · 1\sh 5\smin waiting/);
export const CannotKeepAwake = showsAwake(going('unsupported'), /cannot keep this computer awake/);
export const WaitingLetsItSleep = showsAwake(going('released', { status: 'waiting', step: 'approve' }), /does not keep the computer awake/);
