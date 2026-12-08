import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';
import { demoRequests } from './demo-network';

const gib = 1024 ** 3;
// Plans computed by the real memory planner for a 7.6B Qwen2 model on one 24 GB GPU.
const plans = {"fit": {"total_bytes": 20123762810, "trainable_parameters": 40370176, "total_parameters": 7615616512, "parts": {"weights": 15392713728, "gradients": 161480704, "optimizer": 322961408, "activations": 3602361876, "overhead": 644245094}, "fit": {"usable_bytes": 23708219473, "device_bytes": 25769803776, "headroom_bytes": 3584456663, "status": "fits"}, "advice": [], "settings": {"method": "lora", "precision": "bf16", "learning_rate": 0.0002, "weight_decay": 0.0, "optimizer": "adamw", "micro_batch_size": 2, "gradient_accumulation_steps": 8, "sequence_length": 2048, "packing": true, "gradient_checkpointing": true, "chunked_loss": true, "warmup_steps": 18, "scheduler": "cosine", "max_grad_norm": 1.0, "strategy": "single", "devices": 1, "attention": "sdpa", "checkpoint_every": 120, "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "rslora": false, "dora": false}}, "tokens_per_step": 32768, "tokens_per_second": 1396, "effective_batch_size": 16, "model": {"parameters": 7615616512, "layers": 28, "hidden_size": 3584, "vocabulary": 152064, "context": 32768, "model_type": "qwen2"}, "hardware": {"backend": "cuda", "memory_bytes": 25769803776, "name": "RTX 4090 workstation"}}, "big": {"total_bytes": 72615645143, "trainable_parameters": 40370176, "total_parameters": 7615616512, "parts": {"weights": 15392713728, "gradients": 161480704, "optimizer": 322961408, "activations": 56094244208, "overhead": 644245094}, "fit": {"usable_bytes": 23708219473, "device_bytes": 25769803776, "headroom_bytes": -48907425670, "status": "too_large"}, "advice": [{"change": "save memory by recomputing (gradient checkpointing)", "total_bytes": 22044418498, "settings": {"gradient_checkpointing": true}}, {"change": "use 8-bit AdamW", "total_bytes": 21802197442, "settings": {"optimizer": "adamw_8bit"}}, {"change": "lower examples per pass to 2", "total_bytes": 19881541754, "settings": {"micro_batch_size": 2}}], "settings": {"method": "lora", "precision": "bf16", "learning_rate": 0.0002, "weight_decay": 0.0, "optimizer": "adamw", "micro_batch_size": 4, "gradient_accumulation_steps": 8, "sequence_length": 2048, "packing": true, "gradient_checkpointing": false, "chunked_loss": true, "warmup_steps": 18, "scheduler": "cosine", "max_grad_norm": 1.0, "strategy": "single", "devices": 1, "attention": "sdpa", "checkpoint_every": 120, "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "rslora": false, "dora": false}}, "tokens_per_step": 65536, "tokens_per_second": 1822, "effective_batch_size": 32, "model": {"parameters": 7615616512, "layers": 28, "hidden_size": 3584, "vocabulary": 152064, "context": 32768, "model_type": "qwen2"}, "hardware": {"backend": "cuda", "memory_bytes": 25769803776, "name": "RTX 4090 workstation"}}};
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Train bigger models',
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const versions = (mlResponses['/api/v1/model-versions/'] as Record<string, unknown>[]).map(version => version.id === 1
      ? { ...version, model_name: 'Qwen2.5 7B Instruct', revision_no: 1, architecture_ref: 'modelanvil.safetensors.v1',
          capabilities: { ...(version.capabilities as object), train: { eligible: true, experimental: true, recipes: ['full_sft', 'lora_adapter', 'qlora_adapter'], reason: '' } } } : version);
    context.msw.use(
      http.get('/api/v1/model-versions/', () => HttpResponse.json({ results: versions, next: null })),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
      http.get('/api/v1/worker-inventory/', () => HttpResponse.json({ results: [
        { id: 1, name: 'RTX 4090 workstation', pool: 1, pool_name: 'Research', status: 'available', connection_state: 'connected', last_heartbeat_at: new Date().toISOString(),
          capabilities: { training_runtime: 'any-model', memory_bytes: 64 * gib, gpu_backend: 'cuda', gpu_device: 'cuda:0', gpu_count: 1, gpu_memory_bytes: 24 * gib } },
      ], next: null })),
      http.post('/api/v1/training-runs/memory-plan/', async ({ request }) => {
        const body = await request.json() as { training: Record<string, unknown> };
        const training = body.training || {};
        const start = context.parameters.oversized === true && !('gradient_checkpointing' in training);
        const big = start || training.gradient_checkpointing === false || Number(training.micro_batch_size ?? 2) > 2;
        const plan = big ? plans.big : plans.fit;
        return HttpResponse.json({ ...plan, settings: { ...plan.settings, ...training, lora: { ...plan.settings.lora, ...(training.lora as object | undefined) } } });
      }),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

async function openSettings(canvasElement: HTMLElement) {
  const canvas = within(canvasElement);
  await userEvent.click(await canvas.findByRole('button', { name: 'Advanced settings' }));
  const base = canvas.getByLabelText('Base model version', { exact: true });
  await waitFor(() => expect(within(base).getAllByRole('option').length).toBeGreaterThan(1));
  await userEvent.selectOptions(base, '1');
  const panel = within(await canvas.findByRole('region', { name: /Training settings/ }));
  await userEvent.click(panel.getByRole('button', { name: 'LoRA' }));
  return panel;
}

export const FitsOnOneGpu: Story = {
  parameters: { demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const panel = await openSettings(canvasElement);
    await expect(await panel.findByText('Fits comfortably')).toBeVisible();
    await expect(panel.getByText(/qwen2 · 7.6B parameters/)).toBeVisible();
    expect(demoRequests.some(request => request.path === '/api/v1/training-runs/' && request.method === 'POST')).toBe(false);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const TooLarge: Story = {
  parameters: { oversized: true, demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const panel = await openSettings(canvasElement);
    await expect(await panel.findByRole('button', { name: 'Make it fit' })).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const MakeItFit: Story = {
  parameters: { oversized: true, demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const panel = await openSettings(canvasElement);
    await expect(await panel.findByText(/This would run out of memory. To fit: save memory by recomputing/)).toBeVisible();
    await userEvent.click(panel.getByRole('button', { name: 'Make it fit' }));
    await expect(await panel.findByText('Fits comfortably')).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const DarkMakeItFit: Story = { ...MakeItFit, name: 'Dark make it fit', parameters: { ...MakeItFit.parameters, demoTheme: 'dark' } };
