import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, userEvent, within } from 'storybook/test';
import { PreflightChecklist, type PreflightReport } from '../components/training/PreflightChecklist';
import '../design-system/index.css';
import './workbench-stories.css';

// Synthetic token IDs: the first seven ("User: Where is my order?\n") are context, the reply is learned.
const ids = [4093, 42, 7713, 314, 957, 1349, 47, 198, 9519, 9531, 42, 1074, 1349, 3215, 15103, 6157, 30, 198];
const learned = ids.map((_, index) => index >= 11);
const second = [4093, 42, 6721, 5560, 47, 198, 9519, 9531, 42, 18452, 30, 198];

const report: PreflightReport = {
  status: 'approved', recipe_type: 'qlora_adapter', execution_mode: 'worker', preflight_token: 'synthetic-preview-only', expires_in_seconds: 300,
  checks: [
    { check: 'pinned-inputs', category: 'inputs', status: 'pass', blocking: true, reason: 'Exact dataset, model and tokenizer revisions are pinned.' },
    { check: 'optimization-profile', category: 'compatibility', status: 'pass', blocking: true, reason: 'FP32 adapters on a four-bit base; conversations learn the assistant replies.' },
    { check: 'device-admission', category: 'capacity', status: 'pass', blocking: true, reason: 'The named local device must be idle across cooperating API and training processes.' },
  ],
  blocking_checks: [],
  samples: [
    { sample_id: 'support-0001', token_count: ids.length, text_preview: 'User: Where is my order?\nAssistant: It ships tomorrow morning.\n', token_ids: ids, learned, learned_token_count: learned.filter(Boolean).length },
    { sample_id: 'support-0002', token_count: second.length, text_preview: 'User: Cancel it please.\nAssistant: Done.\n', token_ids: second, learned: second.map((_, index) => index >= 9), learned_token_count: 3 },
  ],
  sample_count: 240,
  pins: { chat_sft: true, runtime: 'modelanvil.smollm2-mlx-qlora.v1' },
  requirements: { runtime: 'modelanvil.smollm2-mlx-qlora.v1', cpu_slots: 1, memory_bytes: 8589934592, storage_bytes: 157286400, accelerator: { device: { id: 'mlx:0', backend: 'mlx', name: 'Apple M3 Pro' } },
    gpu_count: 1, precision: 'fp32', storage_assumption: 'Frozen four-bit base plus FP32 adapters and optimizer state per checkpoint; shared local host.' },
  budget: { requested: 240, unit: 'optimizer_steps', remaining: '2760', limit: '3000', committed: '240' },
  estimate: { known: false, source: 'No measured pilot in this fixture', assumptions: [], units: { duration: 'seconds' }, currency: null, uncertainty: 'Unknown', total_tokens: 1200, estimated_cost: { known: false, reason: 'No recorded rate' } },
  capacity_note: 'Capacity is observed during preview.', runtime_scope: { targets: [], available: [], unavailable: [] },
};

const meta = {
  title: 'ModelAnvil/Training/Chat fine-tuning on Mac', parameters: { layout: 'fullscreen' },
  beforeEach({ parameters }) { document.documentElement.dataset.theme = parameters.demoTheme ?? 'light'; },
  decorators: [Story => <main className="workbench-story-canvas"><Story /></main>],
} satisfies Meta;
export default meta;
type Story = StoryObj<typeof meta>;

async function openSamples(canvasElement: HTMLElement) {
  const canvas = within(canvasElement);
  await userEvent.click(canvas.getByText(/Encoded training samples/));
  await userEvent.click(canvas.getAllByText('Exact token IDs · learned tokens highlighted')[0]);
  return canvas;
}

export const LearnsRepliesOnly: Story = {
  render: () => <PreflightChecklist report={report} onLaunch={() => {}} focusOnReport={false} />,
  play: async ({ canvasElement }) => {
    const canvas = await openSamples(canvasElement);
    await expect(canvas.getByText(/learns only the assistant replies/)).toBeVisible();
    await expect(canvas.getByText('18 tokens · learns 7 reply tokens (39%)')).toBeVisible();
    await expect(canvasElement.querySelectorAll('.wb-token-ids code.wb-token-learned').length).toBeGreaterThanOrEqual(7);
    await expect(canvas.getByRole('button', { name: 'Start training' })).toBeEnabled();
  },
};

export const LearnsRepliesOnlyDark: Story = { ...LearnsRepliesOnly, parameters: { demoTheme: 'dark' } };
