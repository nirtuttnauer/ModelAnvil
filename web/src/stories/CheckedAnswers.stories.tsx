import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, within } from 'storybook/test';
import { CheckedAnswers } from '../components/alignment/CheckedAnswers';
import '../design-system/index.css';
import '../pages/styles/ml-pages.css';
import './workbench-stories.css';

const passRates = [0.25, 0.25, 0.5, 0.25, 0.5, 0.75, 0.5, 0.75, 0.75, 1];
const run = {
  algorithm: 'grpo', total_steps: 12, execution_pins: { runtime: 'modelanvil.smollm2-cpu-rlhf.v1' },
  metrics_history: passRates.flatMap((rate, index) => [{ phase: 'rollout', generated_tokens: 16 }, { phase: 'score', pass_rate: rate, sequence: index }, { phase: 'policy_update', pass_rate: rate }]),
  rollouts_log: [{ answer: ' 14', reward: 1 }, { answer: ' 14', reward: 1 }, { answer: ' 41', reward: 0 }, { answer: ' 14', reward: 1 }],
};

const meta = {
  title: 'ModelAnvil/Alignment/Checked-answer RL', parameters: { layout: 'fullscreen' },
  beforeEach({ parameters }) { document.documentElement.dataset.theme = parameters.demoTheme ?? 'light'; },
  decorators: [Story => <main className="workbench-story-canvas" style={{ maxWidth: 880 }}><Story /></main>],
} satisfies Meta;
export default meta;
type Story = StoryObj<typeof meta>;

export const LearningFromChecks: Story = {
  render: () => <CheckedAnswers run={run} />,
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await expect(canvas.getByText('Sampled answers checked correct went from 25% to 100% (up 75 points) over 10 updates.')).toBeVisible();
    await expect(canvas.getByText('Experimental')).toBeVisible();
    await expect(canvas.getAllByText('Passed')).toHaveLength(3);
  },
};
export const LearningFromChecksDark: Story = { ...LearningFromChecks, parameters: { demoTheme: 'dark' } };
export const NotStarted: Story = {
  render: () => <CheckedAnswers run={{ ...run, metrics_history: [], rollouts_log: [] }} />,
  play: async ({ canvasElement }) => {
    await expect(within(canvasElement).getByText(/No answers checked yet/)).toBeVisible();
  },
};
