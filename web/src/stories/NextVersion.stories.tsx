import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, fn, userEvent, waitFor } from 'storybook/test';
import { BuildProgress } from '../components/models/BuildProgress';
import { ModelFixes } from '../components/models/ModelFixes';
import type { BuildCase, BuildDetail, BuildVerdict, VersionChoice } from '../api/model-builds';
import type { Conflict, ModelFixes as Fixes, NextPlan, PlanChoices } from '../api/next-versions';
import '../design-system/index.css';

const MODEL = 'a0000000-0000-4000-8000-000000000001', BUILD = 'b0000000-0000-4000-8000-000000000002', AT = '2026-12-28T08:00:00Z';
const MESSAGES: [string, string][] = [
  ['My parcel went to the old address', 'delivery'], ['The invoice shows two seats, I have one', 'billing'], ['Your app logs me out every hour', 'access'], ['Can I get the receipt again?', 'billing'],
  ['The code by SMS never arrives', 'access'], ['The box was open when it came', 'delivery'], ['Why is VAT missing on my bill?', 'billing'], ['I was charged after I cancelled', 'billing'],
  ['The courier left it with a neighbour', 'delivery'], ['I cannot change my password', 'access']];

/** Synthetic corrections in every state. */
const fixes = (): Fixes => ({
  fixes: [...MESSAGES.map(([message, answer], n) => ({ id: `f${n}`, message, answer, turns: 1, state: 'chosen' as const, version: null, report_id: `r${n}`, created_at: AT })),
    { id: 'w1', message: 'Is there a student price?', answer: 'billing', turns: 1, state: 'waiting', version: null, report_id: null, created_at: AT },
    { id: 'u1', message: 'The reset link never arrives', answer: 'access', turns: 1, state: 'used', version: 2, report_id: 'r99', created_at: AT }],
  counts: { waiting: 1, chosen: 10, building: 0, used: 1 },
  unassigned: { groups: [{ name: 'support-tickets', count: 2 }], examples: [
    { id: 'o1', from: 'support-tickets', message: 'Two parcels, only one came', answer: 'delivery', created_at: AT }, { id: 'o2', from: 'support-tickets', message: 'I was charged twice', answer: 'refunds', created_at: AT }] },
});
const CONFLICT: Conflict = { fix: 'f7', input: 'I was charged after I cancelled', answer: 'billing', same: true, choice: null, earlier: [{ input: 'I was charged after I cancelled', answer: 'access', source: { kind: 'version', version: 2 } }] };

function plan(choices: PlanChoices, conflicts: Conflict[]): NextPlan {
  const settled = conflicts.map(item => ({ ...item, choice: choices.settled[item.fix] ?? null })), open = settled.filter(item => !item.choice).length;
  const learned = MESSAGES.map(([message, answer], n) => ({ id: `f${n}`, message, answer })).filter(row => !settled.some(item => item.fix === row.id && item.choice !== 'correction'));
  const replaced = settled.filter(item => item.choice === 'correction').map(item => ({ message: item.input, answer: item.earlier[0].answer, source: item.earlier[0].source, by: item.fix }));
  return { digest: `digest-${JSON.stringify(choices)}`, version: 3, base: { build_id: 'b1', version: 2 }, compared: { kind: 'live', version: 2 }, job: { task: 'classification', labels: ['billing', 'access', 'delivery'], language: 'English' },
    test: { version: 1, name: 'Blind test of support-tickets', cases: 40 }, base_model: 'SmolLM2-135M-Instruct',
    rows: { before: 78, kept: 78 - replaced.length, fixes: learned.length, more: choices.more_rows, total: 78 - replaced.length + learned.length + choices.more_rows }, fixes: learned.length, few_fixes: learned.length > 0 && learned.length < 10,
    added: learned, replaced, left_out: [{ message: 'Where do I find the invoice?', answer: 'billing', source: { kind: 'version', version: 2 }, reason: 'repeats_test' }],
    conflicts: settled, open_conflicts: open, minutes: { low: 9, high: 14, measured: true }, ready: !open, steps: [], more_rows_choices: [0, 12, 24, 48], teachers: [] };
}

const handlers = (conflicts: Conflict[] = []) => [
  http.get('/api/v1/built-models/:id/fixes/', () => HttpResponse.json(fixes())),
  http.post('/api/v1/built-models/:id/next-version/preview/', async ({ request }) => HttpResponse.json(plan(await request.json() as PlanChoices, conflicts))),
];

const choice = (more: Partial<VersionChoice> = {}): VersionChoice => ({ name: 'support-tickets', live: false, live_version: 2, something_live: true, compare_again: false, kept: null, stopped: null, ...more });
const SCORES: Record<BuildVerdict, [number, number, number, number, number]> = { better: [36, 27, 11, 2, 0.0225], worse: [24, 34, 1, 11, 0.0063], no_clear_difference: [33, 31, 4, 2, 0.6875], too_few_cases: [15, 11, 5, 1, 0.2188] };

/** Version 3 of a model, scored against version 2. Synthetic counts; ranges are rounded 95% Wilson intervals. */
function finished(outcome: BuildVerdict, decision: VersionChoice = choice()): BuildDetail {
  const [mine, other, wins, losses, p] = SCORES[outcome], total = outcome === 'too_few_cases' ? 20 : 40;
  const wilson = (k: number) => { const z = 1.96, r = k / total, d = 1 + z * z / total, c = (r + z * z / (2 * total)) / d, w = z * Math.sqrt(r * (1 - r) / total + z * z / (4 * total * total)) / d; return { lower: c - w, upper: Math.min(1, c + w) }; };
  const cases: BuildCase[] = Array.from({ length: wins + losses }, (_, n) => { const [input, expected] = MESSAGES[n % MESSAGES.length], wrong = expected === 'billing' ? 'access' : 'billing', won = n < wins;
    return { id: `c${n + 1}`, input: `${input}${n >= MESSAGES.length ? ' again' : ''}`, expected, target: expected, base_answer: wrong, base_passed: false, compared_answer: won ? wrong : expected, compared_passed: !won, trained_answer: won ? expected : wrong, trained_passed: won }; });
  const evaluation = { outcome, cases: total, trained_passed: mine, compared_passed: other, base_passed: 14, wins, losses, p_value: p, against: 'live' as const, against_version: 2, trained_score: mine / total, compared_score: other / total, base_score: 14 / total,
    trained_range: wilson(mine), compared_range: wilson(other), base_range: wilson(14), test_author: 'both' as const, test_authors: { teacher: 28, person: 12 } };
  return { build_id: BUILD, name: 'support-tickets', model: { id: MODEL, name: 'Support tickets', version: 3 }, status: 'completed', step: 'deploy', review: 'skip', deploy_policy: 'never', error: '', created_at: AT, started_at: AT, finished_at: '2026-12-28T08:12:00Z', approved_at: null,
    training_run: 'r1', dataset_revision: 9, written: 0, kept: 0, worked_seconds: 720, waited_seconds: 0, teacher_model: '', teacher_choice: { where: 'nobody' },
    steps: [['test', 'Use the approved blind test'], ['train', 'Train'], ['evaluate', 'Compare with the live version'], ['deploy', 'You choose what goes live']].map(([id, title]) => ({ id, title, state: id === 'deploy' ? 'skipped' : 'done', note: '', started_at: AT, finished_at: AT })),
    spec: { name: 'support-tickets', description: 'Sort support messages.', task: 'classification', labels: ['billing', 'access', 'delivery'], language: 'English', parameters: 135e6, device: 'laptop', latency_ms: null, metric: 'label', examples: 48, test_cases: 60 },
    test_cases: [], verdict: outcome, evaluation, deployment: null, decision,
    result: { evaluation, cases, trained_model: 'c0000000-0000-4000-8000-000000000003', compared: { kind: 'live', model: 'm2', version: 2 },
      learned: { asked: 10, right: 9, cases: MESSAGES.map(([input, answer], n) => ({ id: `f${n}`, input, answer, trained_answer: n === 6 ? 'access' : answer, trained_passed: n !== 6 })) } } };
}

const meta = {
  title: 'ModelAnvil/Actions/Next version', component: ModelFixes, args: { token: 'demo', modelId: MODEL, onStarted: fn() },
  decorators: [Story => <main style={{ maxWidth: 860, padding: 16 }}><h1 className="visually-hidden">Model</h1><h2 className="visually-hidden">Next version</h2><Story /></main>],
} satisfies Meta<typeof ModelFixes>;
export default meta;
type Story = StoryObj<typeof meta>;

async function fits(root: HTMLElement) {
  for (const box of root.querySelectorAll<HTMLElement>('.next-version, .next-plan, .next-fixes, .next-decision, .next-changes, .blind-scores')) await expect(box.scrollWidth).toBeLessThanOrEqual(box.clientWidth + 1);
}
const started: unknown[] = [];

/** Ten corrections without a contradiction need one confirmation. */
export const TenCorrections: Story = { beforeEach({ msw }) {
  started.length = 0;
  msw.use(...handlers(), http.post('/api/v1/built-models/:id/next-version/', async ({ request }) => { started.push(await request.json()); return HttpResponse.json(finished('better'), { status: 201 }); }));
}, play: async ({ canvas, canvasElement, args }) => {
  await userEvent.click(await canvas.findByRole('button', { name: 'Plan the next version' }));
  await expect(await canvas.findByText('10 corrections')).toBeVisible();
  await expect(canvas.getByText('78 of 78 rows from version 2')).toBeVisible();
  await expect(canvas.getByText(/It never goes live by itself/)).toBeVisible();
  await expect(started).toHaveLength(0);
  await fits(canvasElement);
  const start = canvas.getByRole('button', { name: 'Build version 3' });
  await waitFor(() => expect(start).toBeEnabled());
  await userEvent.click(start);
  await waitFor(() => expect(args.onStarted).toHaveBeenCalled());
  await expect(started).toEqual([{ settled: {}, more_rows: 0, digest: 'digest-{"settled":{},"more_rows":0}' }]);
} };

/** A contradiction holds the start back until a person says which answer is right. */
export const Contradiction: Story = { beforeEach({ msw }) { msw.use(...handlers([CONFLICT])); }, play: async ({ canvas, canvasElement }) => {
  await userEvent.click(await canvas.findByRole('button', { name: 'Plan the next version' }));
  await expect(await canvas.findByText('1 correction contradicts an earlier row')).toBeVisible();
  await expect(canvas.getByRole('button', { name: 'Build version 3' })).toBeDisabled();
  await expect(canvas.queryByText('Both are right')).toBeNull();
  await waitFor(() => expect(canvas.getByRole('radio', { name: /Your correction: billing/ })).toBeEnabled());
  await userEvent.click(canvas.getByRole('radio', { name: /Your correction: billing/ }));
  await expect(await canvas.findByText('1 earlier row replaced')).toBeVisible();
  await waitFor(() => expect(canvas.getByRole('button', { name: 'Build version 3' })).toBeEnabled());
  await fits(canvasElement);
} };

const given: unknown[] = [];
/** Old examples go to a model only after the person confirms, and what it can't learn says why. */
export const OldExamples: Story = { beforeEach({ msw }) {
  given.length = 0;
  msw.use(...handlers(), http.post('/api/v1/built-models/:id/fixes/', async ({ request }) => { given.push(await request.json()); return HttpResponse.json({ ...fixes(), added: 1, refused: [{ id: 'o2', message: 'I was charged twice', reason: '"refunds" is not one of this model\'s labels.' }] }); }));
}, play: async ({ canvas }) => {
  await userEvent.click(await canvas.findByText('2 saved examples belong to no model'));
  await userEvent.click(canvas.getByRole('button', { name: 'All 2 saved under "support-tickets"' }));
  await expect(canvas.getByText(/Give 2 examples to this model/)).toBeVisible();
  await expect(given).toHaveLength(0);
  await userEvent.click(canvas.getByRole('button', { name: 'Give to this model' }));
  await expect(await canvas.findByText('1 example added.')).toBeVisible();
  await expect(canvas.getByText(/is not one of this model's labels/)).toBeVisible();
  await expect(given).toEqual([{ from: 'support-tickets' }]);
} };

const shown = (build: BuildDetail): Pick<Story, 'render'> => ({ render: () => <BuildProgress token="demo" buildId={BUILD} initial={build} /> });
const used: unknown[] = [];

/** Even a better version shows the cases it got newly wrong, and waits for a person. */
export const Better: Story = { ...shown(finished('better')), beforeEach({ msw }) {
  used.length = 0;
  msw.use(http.post('/api/v1/model-builds/:id/use/', async ({ request }) => { used.push(await request.json()); const live = finished('better', choice({ live: true, live_version: 3 })); return HttpResponse.json({ ...live, result: { ...live.result, used: { by: { name: 'Rina Levi' }, at: AT, outcome: 'better', instead_of: 2 } } }); }));
}, play: async ({ canvas, canvasElement }) => {
  await expect(canvas.getByText('Better than version 2')).toBeVisible();
  await expect(canvas.getByText('2 cases became wrong')).toBeVisible();
  await expect(canvas.getByText('11 cases are now right')).toBeVisible();
  await expect(canvas.getByText('Learned: 9 of 10 corrections answered as corrected')).toBeVisible();
  await expect(canvas.queryByRole('button', { name: /anyway/ })).toBeNull();
  await fits(canvasElement);
  await expect(used).toHaveLength(0);
  await userEvent.click(canvas.getByRole('button', { name: 'Use version 3' }));
  await expect(await canvas.findByText(/Version 3 is live as "support-tickets"\. Rina Levi chose it\./)).toBeVisible();
  await expect(used).toEqual([{ outcome: 'better' }]);
} };

/** A worse version needs a clear yes. */
export const Worse: Story = { ...shown(finished('worse')), play: async ({ canvas }) => {
  await expect(canvas.getByText('Worse than version 2')).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'Use version 3' }));
  await expect(canvas.getByRole('button', { name: 'Use version 3 anyway' })).toBeDisabled();
  await userEvent.click(canvas.getByRole('checkbox', { name: 'I know it did worse and want to use it' }));
  await expect(canvas.getByRole('button', { name: 'Use version 3 anyway' })).toBeEnabled();
} };

/** Keeping the live version leaves the new one to try. */
export const NoClearDifference: Story = { ...shown(finished('no_clear_difference')), beforeEach({ msw }) {
  msw.use(http.post('/api/v1/model-builds/:id/keep/', () => HttpResponse.json(finished('no_clear_difference', choice({ kept: { version: 2, by: { name: 'Rina Levi' }, at: AT } })))));
}, play: async ({ canvas }) => {
  await expect(canvas.getByText(/More corrections, or a larger blind test/)).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'Keep version 2' }));
  await expect(await canvas.findByText(/You are staying with version 2/)).toBeVisible();
  await expect(canvas.getByRole('link', { name: 'Try it first' })).toHaveAttribute('href', '#chat?model_version=c0000000-0000-4000-8000-000000000003');
} };

/** Another version went live after the comparison, so its result says nothing about this switch. */
export const LiveVersionChanged: Story = { ...shown(finished('better', choice({ live_version: 1, compare_again: true }))), play: async ({ canvas }) => {
  await expect(canvas.getByText(/Compare again with version 1, which is live/)).toBeVisible();
  await expect(canvas.getByRole('button', { name: 'Compare again' })).toBeEnabled();
  await expect(canvas.queryByRole('button', { name: 'Use version 3' })).toBeNull();
} };

/** Far better than the base model and level with the live version: the result names the version it was compared with, and a person can still switch. */
export const LevelWithLive: Story = { ...shown((() => {
  const build = finished('no_clear_difference'), evaluation = { ...build.result.evaluation!, base_passed: 0, base_score: 0, base_range: { lower: 0, upper: 0.09 } };
  return { ...build, evaluation, result: { ...build.result, evaluation } };
})()), beforeEach({ msw }) {
  used.length = 0;
  msw.use(http.post('/api/v1/model-builds/:id/use/', async ({ request }) => { used.push(await request.json()); return HttpResponse.json(finished('no_clear_difference', choice({ live: true, live_version: 3 }))); }));
}, play: async ({ canvas }) => {
  await expect(canvas.getByText('No clear difference from version 2')).toBeVisible();
  await expect(canvas.queryByText(/Held back/)).toBeNull();
  await userEvent.click(canvas.getByRole('button', { name: 'Use version 3' }));
  await expect(canvas.getByText('The blind test does not show that this version is better.')).toBeVisible();
  await userEvent.click(canvas.getByRole('button', { name: 'Use version 3 anyway' }));
  await expect(await canvas.findByText(/Version 3 is live as "support-tickets"/)).toBeVisible();
  await expect(used).toEqual([{ outcome: 'no_clear_difference' }]);
} };

/** The live version was deleted, so only the base model was left to compare with. There is still one choice, not two. */
export const OnlyTheBaseModelLeft: Story = { ...shown((() => {
  const build = finished('no_clear_difference', choice({ live_version: null, something_live: false })), { compared_passed, compared_score, compared_range, against_version, ...rest } = build.result.evaluation!;
  const evaluation = { ...rest, against: 'base' as const };
  return { ...build, evaluation, result: { ...build.result, evaluation, cases: [] } };
})()), play: async ({ canvas }) => {
  await expect(canvas.queryByText(/Held back/)).toBeNull();
  await expect(canvas.queryByRole('button', { name: 'Use it anyway' })).toBeNull();
  await expect(canvas.getByRole('button', { name: 'Use version 3' })).toBeEnabled();
} };
