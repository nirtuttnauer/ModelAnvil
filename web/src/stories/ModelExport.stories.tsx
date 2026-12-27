import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';

const runId = '30000000-0000-4000-8000-000000000001';
const options = [
  { format: 'native', label: 'Safetensors snapshot (ZIP)', extension: 'zip', description: 'Includes model weights, tokenizer files and provenance. Adapter weights remain separate from the base.' },
  { format: 'adapter', label: 'LoRA adapter only (ZIP)', extension: 'zip', description: 'Requires the exact base model recorded in the provenance.' },
  { format: 'json', label: 'Snapshot manifest (JSON)', extension: 'json', description: 'Artifact references and provenance only; weights are downloaded with the ZIP options.' },
];
const demoZip = 'UEsDBBQAAAAIAKK0Tl1tQqhIfgAAACRFAAAIAAAAREVNTy50eHTty7ENwjAQAMCeKX6CjELjCSB+EYsQo2AE2Z4p6O76K8c2lhxtjjL6flx7v0d+n30fU5x7PHrNNT7Zbst4xWXPaNu8vmvW6VRUVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/XX9QSwECFAMUAAAACACitE5dbUKoSH4AAAAkRQAACAAAAAAAAAAAAAAAgAEAAAAAREVNTy50eHRQSwUGAAAAAAEAAQA2AAAApAAAAAAA';
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Model export',
  parameters: { demoRoute: `#training?tab=current-run&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const original = (mlResponses['/api/v1/training-runs/'] as Record<string, unknown>[])[0];
    const state = context.parameters.exportState;
    const originalPicker = Object.getOwnPropertyDescriptor(window, 'showSaveFilePicker');
    // Demo exports are small placeholder files; use a normal browser download in the preview.
    Object.defineProperty(window, 'showSaveFilePicker', { configurable: true, value: undefined });
    let downloads = 0;
    const hub = context.parameters.hubPublish as undefined | 'ready' | 'blocked';
    const hubStatus = hub === 'blocked'
      ? { can_publish: false, reasons: ['The connected token can only read. Reconnect with a token that can write to repositories.'], owners: ['nir-t'], suggested_repo: 'nir-t/support-slm-v2', publications: [], public_allowed: false }
      : { can_publish: true, reasons: [], owners: ['nir-t', 'acme-labs'], suggested_repo: 'acme-labs/support-slm-v2', public_allowed: false,
          publications: [{ repo_id: 'acme-labs/support-slm-v1', revision: '9c41e07d'.padEnd(40, '0'), private: true, created: true }] };
    context.msw.use(
      http.get('/api/v1/training-runs/:id/hub-publish/', () => hub ? HttpResponse.json(hubStatus) : HttpResponse.json({ detail: 'Not found.' }, { status: 404 })),
      http.post('/api/v1/training-runs/:id/hub-publish/', async ({ request }) => {
        const body = JSON.parse(await request.text() || '{}') as { repo_id: string };
        return HttpResponse.json({ repo_id: body.repo_id, revision: '4be1f2a9'.padEnd(40, '0'), private: true, created: true, url: `https://huggingface.co/${body.repo_id}`,
          files: ['README.md', 'LICENSE.txt', 'config.json', 'model.safetensors', 'adapter_model.safetensors', 'adapter_config.json', 'tokenizer.json', 'tokenizer_config.json', 'modelanvil-provenance.json'].map(name => ({ name, byte_size: 1 })) }, { status: 201 });
      }),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
      http.get('/api/v1/training-runs/', () => HttpResponse.json({ results: [{ ...original, recipe_type: 'lora_adapter',
        status: state === 'active' ? 'running' : 'completed', export_options: state === 'active' ? [] : options,
        runtime: { execution_mode: 'worker', pins: { runtime: 'modelanvil.smollm2-gpu-sft.v1' } } }], next: null })),
      http.get('/api/v1/training-runs/:id/download/', ({ request }) => {
        downloads++;
        if (state === 'retry' && downloads === 1) return HttpResponse.json({ detail: 'Synthetic export failure' }, { status: 503 });
        const selected = new URL(request.url).searchParams.get('export_format');
        if (!options.some(option => option.format === selected)) return HttpResponse.json({ detail: 'Unsupported demo format' }, { status: 400 });
        const bytes = selected === 'json' ? new TextEncoder().encode(JSON.stringify({ demo_only: true, source: 'Synthetic Storybook export. No model weights are included.' })) : Uint8Array.from(atob(demoZip), c => c.charCodeAt(0));
        let cancelled = false;
        const stream = new ReadableStream({ async start(controller) {
          for (let i = 0; i < bytes.length; i += Math.ceil(bytes.length / 4)) {
            await new Promise(resolve => setTimeout(resolve, 350)); if (cancelled) return;
            controller.enqueue(bytes.slice(i, i + Math.ceil(bytes.length / 4)));
          }
          if (!cancelled) controller.close();
        }, cancel() { cancelled = true; } });
        return new HttpResponse(stream, { headers: { 'Content-Type': selected === 'json' ? 'application/json' : 'application/zip',
          ...(state === 'unknown' ? {} : { 'Content-Length': String(bytes.length) }) } });
      }),
    );
    return () => { if (originalPicker) Object.defineProperty(window, 'showSaveFilePicker', originalPicker); else delete (window as unknown as { showSaveFilePicker?: unknown }).showSaveFilePicker; };
  },
};
export default meta;
type Story = StoryObj<typeof meta>;
async function card(canvasElement: HTMLElement) { return within(await within(canvasElement).findByRole('region', { name: 'Model export' })); }
const download = (format = 'native'): Story['play'] => async ({ canvasElement }) => {
  const exportCard = await card(canvasElement);
  await userEvent.selectOptions(exportCard.getByLabelText('Export format'), format);
  await userEvent.click(exportCard.getByRole('button', { name: 'Download export' }));
  await waitFor(async () => expect(await exportCard.findByText(/^Downloading/)).toBeVisible());
  await waitFor(() => expect(exportCard.getByText('Transfer complete')).toBeVisible(), { timeout: 6000 });
  await expect(exportCard.getByText('Export transferred. Check your browser’s downloads to finish saving.')).toBeVisible();
  canvasElement.dataset.demoVerified = 'passed';
};
export const NativeSnapshot: Story = { play: download() };
export const AdapterOnly: Story = { play: download('adapter') };
export const JsonManifest: Story = { play: download('json') };
export const UnknownSize: Story = { parameters: { exportState: 'unknown' }, play: download() };
export const CancelledDownload: Story = {
  play: async ({ canvasElement }) => {
    const exportCard = await card(canvasElement);
    await userEvent.click(exportCard.getByRole('button', { name: 'Download export' }));
    await waitFor(async () => expect(await exportCard.findByText(/^Downloading/)).toBeVisible());
    await userEvent.click(exportCard.getByRole('button', { name: 'Cancel download' }));
    await waitFor(async () => expect(await exportCard.findByText('Download cancelled. You can start again.')).toBeVisible());
    await expect(exportCard.getByRole('button', { name: 'Download export' })).toBeEnabled();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
export const Retry: Story = {
  parameters: { exportState: 'retry' },
  play: async ({ canvasElement }) => {
    const exportCard = await card(canvasElement);
    await userEvent.click(exportCard.getByRole('button', { name: 'Download export' }));
    await expect(exportCard.findByRole('alert')).resolves.toHaveTextContent('HTTP 503');
    await userEvent.click(exportCard.getByRole('button', { name: 'Retry export' }));
    await waitFor(() => expect(exportCard.getByText('Transfer complete')).toBeVisible(), { timeout: 6000 });
    await expect(exportCard.queryByRole('alert')).not.toBeInTheDocument();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
export const ActiveRun: Story = { parameters: { exportState: 'active' }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement); await waitFor(async () => expect(await canvas.findByRole('region', { name: 'Live training progress' })).toBeVisible());
  await expect(canvas.queryByRole('region', { name: 'Model export' })).not.toBeInTheDocument(); canvasElement.dataset.demoVerified = 'passed';
} };
export const Dark: Story = { ...NativeSnapshot, parameters: { demoTheme: 'dark' } };
export const HistoryExport: Story = { play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  await canvas.findByRole('region', { name: 'Model export' });
  await userEvent.click(canvas.getByRole('tab', { name: 'History' }));
  await userEvent.click(canvas.getByRole('button', { name: 'Inspect run' }));
  const exportCard = await card(canvasElement);
  await userEvent.selectOptions(exportCard.getByLabelText('Export format'), 'json');
  await userEvent.click(exportCard.getByRole('button', { name: 'Download export' }));
  await waitFor(() => expect(exportCard.getByText('Transfer complete')).toBeVisible(), { timeout: 6000 });
  canvasElement.dataset.demoVerified = 'passed';
} };
export const Preview: Story = { play: async ({ canvasElement }) => {
  await expect((await card(canvasElement)).getByRole('button', { name: 'Download export' })).toBeVisible(); canvasElement.dataset.demoVerified = 'passed';
} };

export const PublishToHuggingFace: Story = {
  parameters: { hubPublish: 'ready' },
  play: async ({ canvasElement }) => {
    const exportCard = await card(canvasElement);
    const field = await exportCard.findByLabelText('Repository');
    await expect(field).toHaveValue('acme-labs/support-slm-v2');
    await expect(exportCard.getByRole('checkbox', { name: /Private repository/ })).toBeDisabled();
    await userEvent.clear(field); await userEvent.type(field, 'someone/else');
    await waitFor(async () => expect(await exportCard.findByText(/Publish to one of nir-t, acme-labs/)).toBeVisible());
    await userEvent.clear(field); await userEvent.type(field, 'acme-labs/support-slm-v2');
    await userEvent.click(exportCard.getByRole('button', { name: 'Publish' }));
    await waitFor(async () => expect(await exportCard.findByText(/Created/)).toBeVisible());
  },
};

export const PublishNeedsWriteToken: Story = {
  parameters: { hubPublish: 'blocked' },
  play: async ({ canvasElement }) => {
    const exportCard = await card(canvasElement);
    await waitFor(async () => expect(await exportCard.findByText(/can only read/)).toBeVisible());
    await expect(exportCard.getByRole('link', { name: 'Connect Hugging Face' })).toHaveAttribute('href', '#models?tab=discover');
  },
};
