import type { StoryObj } from '@storybook/react-vite';
import { expect, within, userEvent, waitFor } from 'storybook/test';
import { http, HttpResponse } from 'msw';
import screens from './Screens.stories';

const model = 'storybook-markdown-model';
const secondModel = 'storybook-comparison-model';
const conversationId = 'c0000000-0000-4000-8000-000000000001';
const answer = '## Example answer\n\nUse **published data**.\n\n```python\nprint("ready")\n```';
let savedBody: Record<string, unknown> | null = null;
let inputs: Record<string, unknown>[] = [];

const meta = {
  ...screens,
  title: 'ModelAnvil/Actions/Chat',
  parameters: { demoRoute: '#chat', demoHeading: 'Playground', demoApiPath: '/api/v1/inference/models/' },
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context); savedBody = null; inputs = [];
    let conversations = [{ conversation_id: conversationId, title: 'Markdown example', revision_no: 1,
      messages: [{ role: 'user', content: 'Show an example.' }, { role: 'assistant', content: answer }],
      configuration: { model, device: 'cpu', prompt_format: 'model', temperature: 0, max_tokens: 128 } }];
    let comparisons: Record<string, unknown>[] = [];
    context.msw.use(
      http.get('/api/v1/inference/models/', () => HttpResponse.json({ data: [model, secondModel].map(id => ({ id, name: id === model ? 'Markdown model · Demo' : 'Comparison model · Demo', format: 'safetensors', load_tested: false, chat_template: 'synthetic', devices: ['cpu'], max_tokens: 256, context_limit: 2048 })) })),
      http.get('/api/v1/chat-conversations/', () => HttpResponse.json({ results: conversations, next: null })),
      http.get('/api/v1/chat-comparisons/', () => HttpResponse.json({ results: comparisons, next: null })),
      http.post('/api/v1/inference/chat/completions', async ({ request }) => {
        const body = await request.json() as { model: string };
        inputs.push(body);
        const id = 'chatcmpl-' + (body.model === model ? 'a' : 'b').repeat(32);
        const data = [answer.slice(0, 30), answer.slice(30)].map(content => `data: ${JSON.stringify({ id, choices: [{ delta: { content } }] })}\n\n`).join('') + 'data: [DONE]\n\n';
        return new HttpResponse(data, { headers: { 'Content-Type': 'text/event-stream' } });
      }),
      http.get('/api/v1/chat-reply-ratings/', () => HttpResponse.json([])),
      http.post('/api/v1/chat-reply-ratings/', async ({ request }) => {
        const body = await request.json() as Record<string, unknown>;
        return HttpResponse.json({ rating_id: 'rate-1', conversation_id: body.conversation_id, message_index: body.message_index, rating: body.rating }, { status: 201 });
      }),
      http.delete('/api/v1/chat-reply-ratings/:id/', () => new HttpResponse(null, { status: 204 })),
      http.post('/api/v1/chat-conversations/', async ({ request }) => {
        const body = await request.json() as typeof conversations[0]; savedBody = body;
        const saved = { ...body, conversation_id: conversationId, revision_no: 1 };
        conversations = [saved]; return HttpResponse.json(saved);
      }),
      http.post('/api/v1/chat-comparisons/', async ({ request }) => {
        const body = await request.json() as { responses: { text: string }[]; messages: unknown[] };
        const saved = { comparison_id: 'c0000000-0000-4000-8000-000000000002', conversation_id: conversationId,
          messages: body.messages, vote: '', created_at: '2026-10-14T10:00:00Z', sides: body.responses.map((response, index) => ({ label: index ? 'B' : 'A', text: response.text })) };
        comparisons = [saved]; return HttpResponse.json(saved);
      }),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

export const SavedMarkdownResponse: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByText('Saved conversations', { selector: 'summary' }));
    const select = canvas.getByLabelText('Saved conversation', { exact: true });
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    await userEvent.selectOptions(select, conversationId);
    const transcript = within(canvas.getByRole('log', { name: 'Conversation' }));
    const heading = await transcript.findByRole('heading', { name: 'Example answer' });
    // The assistant bubble fades in; retry until the entry animation finishes.
    await waitFor(() => expect(heading).toBeVisible());
    await expect(transcript.getByRole('button', { name: 'Copy code' })).toBeVisible();
    await expect(transcript.getByRole('button', { name: 'Copy response' })).toBeVisible();
    // Both export formats are offered once a conversation is open.
    await expect(canvas.getByRole('button', { name: 'Export Markdown' })).toBeEnabled();
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const GenerateMarkdownComparison: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const modelSelect = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(modelSelect).getAllByRole('option').length).toBe(3));
    await userEvent.selectOptions(modelSelect, model);
    await userEvent.click(canvas.getByText('Generation settings', { selector: 'summary' }));
    await userEvent.selectOptions(canvas.getByLabelText('Compare with'), secondModel);
    await userEvent.type(canvas.getByLabelText('Message', { exact: true }), 'Show the code.');
    await userEvent.click(canvas.getByRole('button', { name: 'Send message' }));
    const comparison = within(await canvas.findByRole('region', { name: 'Saved model comparison' }));
    await expect(comparison.getAllByRole('heading', { name: 'Example answer' })).toHaveLength(2);
    await expect(comparison.getAllByRole('button', { name: 'Copy code' })).toHaveLength(2);
    await expect(comparison.getAllByRole('button', { name: 'Copy response' })).toHaveLength(2);
    await expect(savedBody).toMatchObject({ messages: [{ role: 'user', content: 'Show the code.' }, { role: 'assistant', content: answer }] });
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const ChatComposerKeyboard: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const modelSelect = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(modelSelect).getAllByRole('option').length).toBe(3));
    await userEvent.selectOptions(modelSelect, model);
    const message = canvas.getByLabelText('Message', { exact: true });
    if (window.innerWidth <= 700) {
      expect(document.documentElement.scrollWidth).toBeLessThanOrEqual(document.documentElement.clientWidth);
      expect(parseFloat(getComputedStyle(message).fontSize)).toBeGreaterThanOrEqual(16);
      for (const label of ['New conversation', 'Send message']) {
        expect(canvas.getByRole('button', { name: label }).getBoundingClientRect().height).toBeGreaterThanOrEqual(44);
      }
    }
    await userEvent.type(message, 'First line');
    await userEvent.keyboard('{Shift>}{Enter}{/Shift}');
    await userEvent.type(message, 'Second line');
    await expect(message).toHaveValue('First line\nSecond line');
    expect(savedBody).toBeNull();
    await userEvent.keyboard('{Enter}');
    await waitFor(async () => expect(await canvas.findByText('Conversation saved.')).toBeVisible());
    const transcript = within(canvas.getByRole('log', { name: 'Conversation' }));
    const heading = await transcript.findByRole('heading', { name: 'Example answer' });
    await waitFor(() => expect(heading).toBeVisible());
    await expect(savedBody).toMatchObject({ messages: [{ role: 'user', content: 'First line\nSecond line' }, { role: 'assistant', content: answer }] });
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const RateAStreamedReply: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const select = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(select).getAllByRole('option').length).toBe(3));
    await userEvent.selectOptions(select, model);
    await userEvent.type(canvas.getByLabelText('Message', { exact: true }), 'Show an example.');
    await userEvent.click(canvas.getByRole('button', { name: 'Send message' }));
    await waitFor(async () => expect(await canvas.findByText('Conversation saved.')).toBeVisible());
    // While the streamed answer is shown, the transcript hides the saved duplicate, so
    // this is the streamed reply's own rating control.
    const rating = canvas.getByRole('button', { name: 'Rate reply helpful' });
    await expect(rating).toHaveAttribute('aria-pressed', 'false');
    await userEvent.click(rating);
    await expect(canvas.getByRole('button', { name: 'Rate reply helpful' })).toHaveAttribute('aria-pressed', 'true');
    await expect(canvas.getByRole('button', { name: 'Rate reply not helpful' })).toHaveAttribute('aria-pressed', 'false');
  },
};

export const OpenToolsFromComposer: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await canvas.findByLabelText('Model', { exact: true });
    await userEvent.click(await canvas.findByRole('button', { name: 'Open tools chat' }));
    await waitFor(() => expect(canvas.getByRole('heading', { name: 'Tools' })).toBeVisible());
  },
};

export const InlineTemperatureControl: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await canvas.findByLabelText('Model', { exact: true });
    const inline = canvasElement.querySelector('.chat-inline-control input') as HTMLInputElement;
    expect(inline).not.toBeNull();
    await userEvent.clear(inline); await userEvent.type(inline, '0.3');
    const inlineMax = canvasElement.querySelectorAll('.chat-inline-control input')[1] as HTMLInputElement;
    // The control clamps an empty value to 1, so replace the selection instead of clearing it.
    await userEvent.tripleClick(inlineMax); await userEvent.keyboard('64');
    const inlineSeed = canvasElement.querySelectorAll('.chat-inline-control input')[2] as HTMLInputElement;
    await userEvent.tripleClick(inlineSeed); await userEvent.keyboard('7');
    await userEvent.click(canvas.getByText('Generation settings', { selector: 'summary' }));
    const panel = within(canvas.getByText('Generation settings').closest('details') as HTMLElement);
    // The inline controls and the settings panel share one draft value each.
    await waitFor(() => expect(Number((panel.getByLabelText('Temperature') as HTMLInputElement).value)).toBeCloseTo(0.3));
    await waitFor(() => expect(Number((panel.getByLabelText('Output tokens') as HTMLInputElement).value)).toBe(64));
    await waitFor(() => expect(Number((panel.getByLabelText('Seed') as HTMLInputElement).value)).toBe(7));
    const inlineFormat = canvasElement.querySelector('.chat-inline-control select') as HTMLSelectElement;
    await userEvent.selectOptions(inlineFormat, 'plain');
    await waitFor(() => expect((panel.getByLabelText('Prompt formatting') as HTMLSelectElement).value).toBe('plain'));
  },
};

export const FavoriteASavedConversation: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByText('Saved conversations', { selector: 'summary' }));
    const select = canvas.getByLabelText('Saved conversation', { exact: true });
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    await userEvent.selectOptions(select, conversationId);
    const star = canvas.getByRole('button', { name: 'Favorite this conversation' });
    await expect(star).toHaveAttribute('aria-pressed', 'false');
    await userEvent.click(star);
    await expect(canvas.getByRole('button', { name: 'Favorite this conversation' })).toHaveAttribute('aria-pressed', 'true');
    await waitFor(() => expect(within(select).getByRole('option', { name: '★ Markdown example' })).toBeInTheDocument());
    await userEvent.click(canvas.getByRole('button', { name: 'Favorite this conversation' }));
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
  },
};

export const ServerRatingSummary: Story = {
  beforeEach(context) {
    context.msw.use(http.get('/api/v1/chat-reply-ratings/summary/', () => HttpResponse.json([
      { conversation_id: conversationId, up: 3, down: 2, total: 5 }])));
  },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByText('Saved conversations', { selector: 'summary' }));
    const select = canvas.getByLabelText('Saved conversation', { exact: true });
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    await userEvent.selectOptions(select, conversationId);
    // Counts come from the server summary when it is available.
    await waitFor(() => expect(canvas.getByLabelText('Rated 3 helpful and 2 not helpful')).toBeInTheDocument());
  },
};

export const RateASavedReply: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByText('Saved conversations', { selector: 'summary' }));
    const select = canvas.getByLabelText('Saved conversation', { exact: true });
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    await userEvent.selectOptions(select, conversationId);
    const helpful = await canvas.findByRole('button', { name: 'Rate reply helpful' });
    await expect(helpful).toHaveAttribute('aria-pressed', 'false');
    await userEvent.click(helpful);
    await expect(canvas.getByRole('button', { name: 'Rate reply helpful' })).toHaveAttribute('aria-pressed', 'true');
    await userEvent.click(canvas.getByRole('button', { name: 'Rate reply not helpful' }));
    await expect(canvas.getByRole('button', { name: 'Rate reply not helpful' })).toHaveAttribute('aria-pressed', 'true');
    await expect(canvas.getByRole('button', { name: 'Rate reply helpful' })).toHaveAttribute('aria-pressed', 'false');
    // Reopen the picker so it re-reads the stored ratings for this conversation.
    await userEvent.click(canvas.getByText('Saved conversations', { selector: 'summary' }));
    await userEvent.click(canvas.getByText('Saved conversations', { selector: 'summary' }));
    await waitFor(() => expect(canvas.getByLabelText('Rated 0 helpful and 1 not helpful')).toBeInTheDocument());
    // Pressing the same thumb again removes the rating.
    await userEvent.click(canvas.getByRole('button', { name: 'Rate reply not helpful' }));
    await expect(canvas.getByRole('button', { name: 'Rate reply not helpful' })).toHaveAttribute('aria-pressed', 'false');
  },
};

export const SavedConversationFiltering: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await canvas.findByLabelText('Model', { exact: true });
    await userEvent.click(await canvas.findByText('Saved conversations', { selector: 'summary' }));
    const search = await canvas.findByLabelText('Search saved conversations');
    await userEvent.type(search, 'zzz');
    await waitFor(() => expect(canvas.queryByRole('option', { name: 'Markdown example' })).not.toBeInTheDocument());
    await expect(canvas.getByText('0 of 1 shown')).toBeVisible();
    await userEvent.clear(search);
    await waitFor(() => expect(canvas.getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    // A term that only appears in the conversation's answer still matches.
    await userEvent.type(search, 'published');
    await waitFor(() => expect(canvas.getByRole('option', { name: 'Markdown example' })).toBeInTheDocument());
    await userEvent.clear(search);
    await userEvent.selectOptions(canvas.getByLabelText('Sort saved conversations'), 'title');
    await expect(canvas.getByText('1 of 1 shown')).toBeVisible();
  },
};

export const OverviewFirstRunHint: Story = {
  parameters: { demoRoute: '#overview', demoHeading: 'Project overview', demoApiPath: '/api/v1/training-runs/' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const title = await canvas.findByRole('heading', { name: 'New here? Get your first reply in a few minutes.' });
    const card = within(title.closest('section') as HTMLElement);
    await expect(card.getByRole('progressbar')).toBeInTheDocument();
    // A fresh browser has no first-run milestones, so the hint names the first step.
    await expect(card.getByText('Check your computer')).toBeInTheDocument();
  },
};

export const ChatStarterPrompts: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const modelSelect = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(modelSelect).getAllByRole('option').length).toBe(3));
    await userEvent.selectOptions(modelSelect, model);
    const starter = await canvas.findByRole('button', { name: 'Explain fine-tuning to a new teammate in two sentences.' });
    await userEvent.click(starter);
    await expect(canvas.getByLabelText('Message', { exact: true })).toHaveValue('Explain fine-tuning to a new teammate in two sentences.');
  },
};

export const CommandPaletteNavigation: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await waitFor(() => expect(canvas.getByRole('button', { name: /Go to/ })).toBeInTheDocument());
    await userEvent.click(canvas.getByRole('button', { name: /Go to/ }));
    const palette = within(await canvas.findByRole('dialog', { name: 'Command palette' }));
    await userEvent.type(palette.getByLabelText('Search pages and actions'), 'fine');
    await userEvent.click(await palette.findByRole('option', { name: /Fine-tune/ }));
    await waitFor(() => expect(canvas.getByRole('heading', { name: 'Fine-tune', level: 1 })).toBeVisible());
  },
};

export const PlaygroundGuideSkills: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const modelSelect = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(modelSelect).getAllByRole('option').length).toBe(3));
    await userEvent.click(canvas.getByRole('button', { name: 'Playground help' }));
    const guide = within(await canvas.findByRole('complementary', { name: 'Playground help' }));
    await expect(guide.getByText('Skills here')).toBeVisible();
    await userEvent.click(guide.getByRole('button', { name: 'Tools' }));
    // Opening a skill leaves the conversation view, so the guide goes with it.
    await waitFor(() => expect(canvas.queryByRole('complementary', { name: 'Playground help' })).not.toBeInTheDocument());
  },
};

export const BaseCompletionDefaults: Story = {
  beforeEach(context) {
    context.msw.use(http.get('/api/v1/inference/models/', () => HttpResponse.json({ data: [
      { id: 'storybook-base-completion', name: 'Tiny base · Demo', format: 'safetensors', chat_template: '', devices: ['cpu'], max_tokens: 64, context_limit: 512, load_tested: false },
      { id: secondModel, name: 'Comparison model · Demo', format: 'safetensors', chat_template: 'synthetic', devices: ['cpu'], max_tokens: 256, context_limit: 2048, load_tested: false },
    ] })),
    http.patch('/api/v1/chat-conversations/:id/', async ({ request, params }) => {
      const body = await request.json() as Record<string, unknown>;
      return HttpResponse.json({ ...body, conversation_id: params.id, revision_no: 2 });
    }));
  },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const select = await canvas.findByLabelText('Model', { exact: true });
    await waitFor(() => expect(within(select).getByRole('option', { name: 'Tiny base · Demo · base completion' })).toBeInTheDocument());
    await userEvent.selectOptions(select, 'storybook-base-completion');
    await waitFor(async () => expect(await canvas.findByText('Base completion model')).toBeVisible());
    await expect(canvas.getByText('Tiny base · Demo · base completion · cpu')).toBeVisible();
    await userEvent.click(canvas.getByText('Generation settings', { selector: 'summary' }));
    await expect(canvas.getByLabelText('Temperature')).toHaveValue(0.7);
    await expect(canvas.getByLabelText('Prompt formatting')).toHaveValue('plain');
    await userEvent.type(canvas.getByLabelText('Message', { exact: true }), 'Once upon a time');
    await userEvent.click(canvas.getByRole('button', { name: 'Send message' }));
    await waitFor(async () => expect(await canvas.findByText('Conversation saved.')).toBeVisible());
    expect(inputs).toHaveLength(1);
    expect(inputs[0]).toMatchObject({ prompt_format: 'plain', temperature: 0.7, messages: [{ role: 'user', content: 'Once upon a time' }] });
    // A continuation keeps the visible history but sends plain text one prompt at a time.
    await userEvent.type(canvas.getByLabelText('Message', { exact: true }), ' and then');
    await userEvent.click(canvas.getByRole('button', { name: 'Send message' }));
    await waitFor(() => expect(inputs).toHaveLength(2));
    expect(inputs[1]).toMatchObject({ prompt_format: 'plain', messages: [{ role: 'user', content: 'and then' }] });
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const ActiveJobsPanel: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const trigger = await canvas.findByRole('button', { name: 'Active jobs' });
    await userEvent.click(trigger);
    const panel = await canvas.findByRole('complementary', { name: 'Active jobs' });
    const jobs = within(panel);
    expect(panel.closest('dialog')?.matches(':modal')).toBe(window.innerWidth < 1200);
    const bounds = panel.getBoundingClientRect();
    expect(bounds.left).toBeGreaterThanOrEqual(0);
    expect(bounds.right).toBeLessThanOrEqual(document.documentElement.clientWidth);
    expect(bounds.bottom).toBeLessThanOrEqual(window.innerHeight);
    const jobName = await jobs.findByText('SmolLM2-135M adapter · MLX');
    await waitFor(() => expect(jobName).toBeVisible());
    await expect(jobs.queryByText('Library helper · cancelled launch')).not.toBeInTheDocument();
    await expect(jobs.getByRole('progressbar', { name: 'SmolLM2-135M adapter · MLX progress' })).toHaveAttribute('value', '31');
    if (window.innerWidth < 1200) {
      await userEvent.click(jobs.getByRole('button', { name: 'Close active jobs' }));
      await expect(trigger).toHaveFocus();
      await userEvent.click(trigger);
      await userEvent.tab();
      expect(panel.isConnected).toBe(false);
      expect(canvas.getByRole('dialog', { name: 'Active jobs' }).contains(document.activeElement)).toBe(true);
    }
    await userEvent.click(canvas.getByRole('button', { name: 'Refresh active jobs' }));
    await userEvent.keyboard('{Escape}');
    await expect(canvas.queryByRole('complementary', { name: 'Active jobs' })).not.toBeInTheDocument();
    await expect(trigger).toHaveFocus();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
