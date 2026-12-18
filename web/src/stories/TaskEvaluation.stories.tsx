import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import { GuidedDecision } from '../components/evaluation/GuidedDecision';
import '../design-system/index.css';
import './storybook.css';

const runId = '40000000-0000-4000-8000-000000000001', evaluationId = '41000000-0000-4000-8000-000000000001';
const prompts = [
  ['How do I get a copy of last month’s invoice?', 'billing', 'billing', 'billing'],
  ['The export button does nothing in Safari.', 'bug', 'bug', 'billing'],
  ['Can you add dark mode to the mobile app?', 'feature', 'feature', 'billing'],
  ['I was charged twice this month.', 'billing', 'billing', 'billing'],
  ['Uploads fail with error 413 since yesterday.', 'bug', 'bug', 'bug'],
  ['Please support SSO with Okta.', 'feature', 'feature', 'feature'],
  ['Why did my plan price go up?', 'billing', 'billing', 'feature'],
  ['The app crashes when I rotate my phone.', 'bug', 'feature', 'bug'],
  ['Could charts export to PNG?', 'feature', 'feature', 'billing'],
  ['Refund my annual plan please.', 'billing', 'billing', 'billing'],
  ['Login loops back to the sign-in page.', 'bug', 'bug', 'billing'],
  ['Add a keyboard shortcut for search.', 'feature', 'feature', 'bug'],
] as const;
const cases = prompts.map(([input_prompt, expected_output, candidate_output, baseline_output], index) => ({
  result_id: index + 1, case_id: `held-${index + 1}`, input_prompt, expected_output, candidate_output, baseline_output,
  score: candidate_output === expected_output ? 1 : 0, passed: candidate_output === expected_output, failure_reason: '', slice_name: 'held_out',
}));
const confusion = (side: 'candidate_output' | 'baseline_output') => Object.fromEntries(['billing', 'bug', 'feature'].map(gold =>
  [gold, Object.fromEntries(['billing', 'bug', 'feature', 'Other'].map(guess => [guess, cases.filter(c => c.expected_output === gold && c[side] === guess).length]))]));
const label = (side: 'candidate_output' | 'baseline_output', name: string) => {
  const tp = cases.filter(c => c.expected_output === name && c[side] === name).length;
  const predicted = cases.filter(c => c[side] === name).length, support = cases.filter(c => c.expected_output === name).length;
  const precision = predicted ? tp / predicted : 0, recall = support ? tp / support : 0;
  return { label: name, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0, support };
};
const side = (key: 'candidate_output' | 'baseline_output') => {
  const per_label = ['billing', 'bug', 'feature'].map(name => label(key, name));
  return { mean_score: cases.filter(c => c[key] === c.expected_output).length / cases.length, pass_rate: cases.filter(c => c[key] === c.expected_output).length / cases.length,
    balanced_accuracy: per_label.reduce((sum, item) => sum + item.recall, 0) / 3, macro_f1: per_label.reduce((sum, item) => sum + item.f1, 0) / 3, per_label, confusion: confusion(key) };
};
const candidate = side('candidate_output'), baseline = side('baseline_output');
const improved = cases.filter(c => c.candidate_output === c.expected_output && c.baseline_output !== c.expected_output).map(c => c.case_id);
const regressed = cases.filter(c => c.candidate_output !== c.expected_output && c.baseline_output === c.expected_output).map(c => c.case_id);
const report = { scorer_type: 'label', cases: cases.length, headline: 'balanced_accuracy', candidate, baseline,
  delta: candidate.balanced_accuracy - baseline.balanced_accuracy,
  changes: { improved: improved.length, regressed: regressed.length, unchanged: cases.length - improved.length - regressed.length, improved_cases: improved, regressed_cases: regressed } };

const meta = {
  title: 'ModelAnvil/Actions/Task evaluation',
  component: GuidedDecision,
  args: { token: 'storybook-demo-only', runId },
  beforeEach({ msw, parameters }) {
    document.documentElement.dataset.theme = parameters.demoTheme ?? 'light';
    const finished = parameters.evaluationState === 'completed';
    msw.use(
      http.get(`/api/v1/training-runs/${runId}/comparison/`, () => HttpResponse.json({
        eligible: true, reason: '', setup_check: false, synthetic: false, held_out_count: cases.length,
        held_out_preview: cases.slice(0, 3).map(({ case_id, input_prompt, expected_output }) => ({ case_id, input_prompt, expected_output })),
        metric: 'Each held-out case is scored with the measure that fits the task. Recording a choice does not deploy the model.',
        existing_run_id: finished ? evaluationId : null, existing_status: finished ? 'completed' : null,
        suggested_scorer: { scorer_type: 'label', scorer_config: { labels: ['billing', 'bug', 'feature'] }, reason: 'The expected answers are 3 repeated labels, so this is scored as classification with balanced accuracy and per-label F1.' },
      })),
      http.get(`/api/v1/evaluation-runs/${evaluationId}/`, () => HttpResponse.json({ run_id: evaluationId, status: 'completed', execution_evidence: { level: 'integrated_execution' }, improvement_decision: null, protocol_ref: { task_report: report } })),
      http.get(`/api/v1/evaluation-runs/${evaluationId}/cases/`, () => HttpResponse.json({ results: cases, next: null, count: cases.length })),
    );
  },
  decorators: [Story => <main className="storybook-panel-frame"><Story /></main>],
} satisfies Meta<typeof GuidedDecision>;
export default meta;
type Story = StoryObj<typeof meta>;

export const ChooseScorer: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('combobox', { name: 'How to score answers' })).toBeVisible());
    await waitFor(() => expect(canvas.getByRole('option', { name: 'Automatic: Classification labels' })).toBeInTheDocument());
    await userEvent.click(canvas.getByRole('checkbox', { name: /I confirm/ }));
  },
};
export const BeforeAndAfter: Story = {
  parameters: { evaluationState: 'completed' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'How this run went' })).toBeVisible());
    await waitFor(async () => expect(await canvas.findByText('+41.7 points')).toBeVisible());
    await userEvent.click(await canvas.findByRole('checkbox', { name: 'Only cases that changed' }));
    await waitFor(() => expect(canvas.getAllByText('Better').length).toBe(6));
  },
};
export const BeforeAndAfterDark: Story = { parameters: { evaluationState: 'completed', demoTheme: 'dark' } };
