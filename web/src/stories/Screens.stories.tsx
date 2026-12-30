import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, within, userEvent, waitFor } from 'storybook/test';
import { delay, http, HttpResponse } from 'msw';
import { App } from '../main';
import { demoHandlers, demoRequests, resetDemoRequests, type DemoState } from './demo-network';
import { resetMlFixtures } from './ml-fixtures';
import { resetWorkspaceFixtures } from './workspace-fixtures';
import { resetDataFixtures } from './data-fixtures';
import { resetOperationsFixtures } from './operations-fixtures';
import { resetDraftMemory } from '../components/shared/Draft';
import './storybook.css';

const meta = {
  title: 'ModelAnvil/Screens',
  component: App,
  parameters: { demoRoute: '#overview' },
  beforeEach({ msw, parameters }) {
    resetDraftMemory();
    resetDemoRequests();
    resetWorkspaceFixtures();
    resetMlFixtures();
    resetOperationsFixtures();
    resetDataFixtures();
    for (const key of Object.keys(sessionStorage)) if (key.startsWith('modelanvil.draft.v1:')) sessionStorage.removeItem(key);
    localStorage.setItem('modelanvil_token', 'key:storybook-demo-only');
    localStorage.setItem('modelanvil_active_project', '1');
    sessionStorage.removeItem('modelanvil_active_project'); sessionStorage.removeItem('modelanvil_token');
    localStorage.setItem('modelanvil_onboarding_collapsed', 'true');
    localStorage.setItem('modelanvil_theme', parameters.demoTheme ?? 'light');
    window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}${parameters.demoRoute}`);
    delete document.getElementById('storybook-root')?.dataset.demoVerified;
    // Each story gets only its own handlers: a previous story's handlers otherwise keep
    // serving stale fixtures for paths the new story does not override.
    (msw as { resetHandlers?: () => void }).resetHandlers?.();
    msw.use(...demoHandlers(parameters.demoState as DemoState));
  },
  decorators: [(Story, context) => <><div className="storybook-demo-banner" role="note">DEMO WORKSPACE · Synthetic data · Actions stay in this Storybook session</div><Story key={context.id} /></>],
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: parameters.demoHeading, level: 1 })).toBeVisible());
    await waitFor(() => expect(canvas.getByRole('button', { name: /Library assistant/ })).toBeInTheDocument());
    await waitFor(() => expect(demoRequests.some(r => r.path === parameters.demoApiPath && r.status === 200)).toBe(true));
    await waitFor(() => expect(canvas.queryAllByRole('alert')).toHaveLength(0));
    await waitFor(() => expect(canvas.queryByText('Loading workspace data…')).not.toBeInTheDocument());
    // Desktop workers answer 404 outside the desktop app, and the screens expect that.
    await expect(demoRequests.filter(r => r.status >= 400 && r.path !== '/api/v1/desktop/workers/')).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed';
    canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
} satisfies Meta<typeof App>;
export default meta;
type Story = StoryObj<typeof meta>;
const apiPaths: Record<string, string> = { Overview: 'training-runs', 'Dataset Bank': 'dataset-bank/sources', Datasets: 'datasets', Annotation: 'labeling-campaigns', Models: 'models', Training: 'fine-tuning/options', Alignment: 'alignment-runs', Evaluation: 'evaluation-runs', Workflows: 'jobs', RAG: 'index-versions', 'Context Lab': 'context-recipe-versions', Releases: 'release-versions', Infrastructure: 'worker-inventory', Budgets: 'usage-events/summary', Audit: 'audit', Observability: 'observability/logs', 'Run Detail': 'run-details/training/30000000-0000-4000-8000-000000000001' };
const headings: Record<string, string> = { Overview: 'Home', RAG: 'Retrieval workbench', Datasets: 'Data', Training: 'Fine-tune', Evaluation: 'Evaluate', Releases: 'Release gate', Audit: 'Audit log', Chat: 'Playground', Observability: 'Logs & metrics' };
const route = (name: string, hash?: string) => ({ demoHeading: headings[name] ?? name, demoApiPath: `/api/v1/${apiPaths[name]}/`, demoRoute: hash ?? `#${name.toLowerCase().replaceAll(' ', '-')}` });
export const Overview: Story = { name: '01 · Overview', parameters: route('Overview') };
export const OverviewNewWorkspace: Story = {
  name: '01b · Overview, new workspace',
  parameters: { ...route('Overview'), demoState: 'empty' },
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    // Nothing was trained or built: the guide's current step is the one hero, with one primary button.
    const hero = await canvas.findByRole('region', { name: /First, check this computer|get a model|Say what your model should do/ });
    await expect(hero.querySelectorAll('[data-variant="primary"]')).toHaveLength(1);
    await expect(canvasElement.querySelector('.next-step')).toBeNull();
    await expect(hero.querySelector('[data-variant="primary"]')).toHaveAttribute('href', '#get-started');
    canvasElement.dataset.demoVerified = 'passed';
    canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const DatasetBank: Story = { name: '02 · Dataset Bank', parameters: route('Dataset Bank') };
export const Datasets: Story = { name: '03 · Datasets', parameters: route('Datasets') };
export const Annotation: Story = { name: '04 · Annotation', parameters: route('Annotation', '#annotation?campaign=60000000-0000-4000-8000-000000000001') };
/** One room of requests, two of them settled, with a teammate's answers waiting to be talked about. */
const labelRoom = { room_id: '90000000-0000-4000-8000-000000000001', name: 'Support requests', question: 'What does this person need?', tool: 'choose', labels: ['Refund', 'Delivery', 'Account'], several: false, guide: 'Choose what they ask for first.',
  answers_needed: 2, decisions: [{ text: 'A late parcel is Delivery, also when they want money back', item: 2, by: 'Noa' }], together: null, progress: { items: 5, settled: 2, talk: 1 }, trainable: '', helper: 'Qwen3 4B', created_by: 'Dana' };
const labelItem = { item_id: '90000000-0000-4000-8000-000000000011', room_id: labelRoom.room_id, number: 3, kind: 'text', name: '', text: 'I was charged twice for the same order. Can you send one payment back?', media: null, state: 'talk', final: null, settled_by: '',
  suggestion: { value: { labels: ['Refund'] }, sure: true, by: 'Qwen3 4B' }, mine: { labels: ['Refund'] }, answers: [{ person: 'a', name: 'Dana', value: { labels: ['Refund'] } }, { person: 'b', name: 'Noa', value: { labels: ['Account'] } }], comments: [{ comment_id: 'c1', person: 'b', name: 'Noa', text: 'Is a double charge an account problem?', created_at: '2026-12-29T10:00:00Z' }] };
const labelStory = { ...route('Label'), demoApiPath: '/api/v1/training-runs/' };
const labelHandlers: Story['beforeEach'] = ({ msw }) => {
  msw.use(http.get('/api/v1/labeling-rooms/', () => HttpResponse.json({ count: 1, next: null, previous: null, results: [labelRoom] })), http.get('/api/v1/labeling-rooms/:room/', () => HttpResponse.json(labelRoom)),
    http.get('/api/v1/labeling-rooms/:room/suggest/', () => HttpResponse.json({ on: true, able: '', name: 'Qwen3 4B', provider: '', left: 0, unsure: 1, sure: 2, working: '' })),
    http.get('/api/v1/labeling-rooms/:room/items/', () => HttpResponse.json({ count: 1, page_size: 60, results: [labelItem] })), http.get('/api/v1/labeling-items/:item/', () => HttpResponse.json(labelItem)));
};
export const Label: Story = {
  name: '04b · Label', parameters: labelStory, beforeEach: labelHandlers,
  play: async ({ canvasElement, parameters }) => {
    await expect(await within(canvasElement).findByRole('link', { name: /Support requests/ })).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const LabelRoom: Story = {
  name: '04c · Label, a room', parameters: { ...labelStory, demoRoute: `#label/${labelRoom.room_id}/3` }, beforeEach: labelHandlers,
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await expect(await canvas.findByRole('heading', { name: 'Support requests' })).toBeVisible();
    await expect(await canvas.findByText('Is a double charge an account problem?')).toBeVisible();
    await expect(await canvas.findByText('Suggestions from Qwen3 4B')).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const Models: Story = { name: '05 · Models', parameters: route('Models') };
export const Training: Story = { name: '06 · Training', parameters: route('Training') };
const specDrafts: unknown[] = [];
export const TrainingDescribed: Story = {
  name: '06b · Training, described in a link',
  parameters: route('Training', '#training?describe=classify%20tickets'),
  beforeEach({ msw }) {
    specDrafts.length = 0;
    // Keep the draft pending so the filled-in description stays on screen.
    msw.use(http.post('/api/v1/model-specs/draft/', async ({ request }) => { specDrafts.push(await request.json()); await delay('infinite'); return new Response(); }));
  },
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Fine-tune', level: 1 })).toBeVisible());
    await waitFor(() => expect(canvas.getByLabelText('What should your model do?')).toHaveValue('classify tickets'));
    await waitFor(() => expect(specDrafts).toEqual([{ description: 'classify tickets', deploy: 'never' }]));
    await expect(window.location.hash).not.toContain('describe=');
    canvasElement.dataset.demoVerified = 'passed';
    canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const Alignment: Story = { name: '07 · Alignment', parameters: route('Alignment') };
export const Evaluation: Story = { name: '08 · Evaluation', parameters: route('Evaluation') };
export const Workflows: Story = { name: '09 · Workflows', parameters: route('Workflows') };
export const Rag: Story = {
  name: '10 · RAG', parameters: route('RAG'),
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    const index = await canvas.findByLabelText('Index version');
    await waitFor(() => expect(within(index).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(index, '60000000-0000-4000-8000-000000000061');
    await userEvent.type(canvas.getByPlaceholderText('Search indexed knowledge chunks…'), 'dataset split integrity');
    await userEvent.click(canvas.getByRole('button', { name: 'Run query' }));
    await waitFor(() => expect(canvas.getAllByRole('button', { name: /Inspect source/ }).length).toBeGreaterThan(0));
    await expect(canvas.getByRole('heading', { name: 'Retrieval ranking' })).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
    canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const ContextLab: Story = {
  name: '11 · Context Lab', parameters: route('Context Lab'),
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    const recipe = await canvas.findByLabelText('Recipe version');
    await waitFor(() => expect(within(recipe).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(recipe, 'a0000000-0000-4000-8000-000000000001');
    await userEvent.click(canvas.getByRole('button', { name: 'Compile context recipe' }));
    await waitFor(async () => expect(await canvas.findByLabelText('Exact compiled prompt')).toBeVisible());
    await expect(canvas.getByText('Estimated token allocation')).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
    canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const Releases: Story = { name: '12 · Releases', parameters: route('Releases') };
export const Infrastructure: Story = { name: '13 · Infrastructure', parameters: route('Infrastructure') };
export const Budgets: Story = { name: '14 · Budgets', parameters: route('Budgets') };
export const Audit: Story = { name: '15 · Audit', parameters: route('Audit') };
export const RunDetail: Story = { name: '16 · Run Detail', parameters: { demoRoute: '#runs/job/40000000-0000-4000-8000-000000000001', demoHeading: 'Run details', demoApiPath: '/api/v1/run-details/job/40000000-0000-4000-8000-000000000001/' } };
export const Recipes: Story = { name: '17 · Recipes', parameters: { demoRoute: '#recipes', demoHeading: 'Recipes', demoApiPath: '/api/v1/recipes/' } };
export const Specialists: Story = { name: '18 · Specialists', parameters: { demoRoute: '#specialists', demoHeading: 'Specialists', demoApiPath: '/api/v1/specialists/' } };
export const Observability: Story = { name: '19 · Logs & metrics', parameters: route('Observability', '#observability?tab=logs') };
export const ObservabilityInference: Story = { name: '19b · Inference metrics', parameters: { ...route('Observability', '#observability?tab=inference'), demoApiPath: '/api/v1/observability/inference/' } };
export const ObservabilityTimeline: Story = { name: '19c · Job timeline', parameters: { ...route('Observability', '#observability?tab=timeline'), demoApiPath: '/api/v1/observability/timeline/' } };
export const Audio: Story = {
  name: '19 · Audio', parameters: { demoRoute: '#audio', demoHeading: 'Audio', demoApiPath: '/api/v1/audio/' },
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Audio', level: 1 })).toBeVisible());
    const job = await canvas.findByLabelText('Job');
    await waitFor(() => expect(within(job).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(job, 'b0000000-0000-4000-8000-000000000001');
    await waitFor(async () => expect(await canvas.findByText('Download WAV')).toBeVisible());
    await waitFor(() => expect(canvas.queryAllByRole('alert')).toHaveLength(0));
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const ToolsChat: Story = {
  name: '20 · Tools chat', parameters: { demoRoute: '#chat', demoHeading: 'Playground', demoApiPath: '/api/v1/tools/' },
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Playground', level: 1 })).toBeVisible());
    await userEvent.click(await canvas.findByRole('button', { name: 'Tools' }));
    const model = await canvas.findByLabelText('Tool model');
    await waitFor(() => expect(within(model).getAllByRole('option').length).toBeGreaterThan(1));
    const runs = canvas.getByLabelText('Recent answers with tools');
    await waitFor(() => expect(within(runs).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(runs, 'b1000000-0000-4000-8000-000000000001');
    await waitFor(async () => expect(await canvas.findByRole('region', { name: 'Answer with tools' })).toBeVisible());
    await waitFor(() => expect(canvas.queryAllByRole('alert')).toHaveLength(0));
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const ResearchChat: Story = {
  name: '21 · Research chat', parameters: { demoRoute: '#chat', demoHeading: 'Playground', demoApiPath: '/api/v1/research-sessions/' },
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Playground', level: 1 })).toBeVisible());
    await userEvent.click(await canvas.findByRole('button', { name: 'Documents & research' }));
    const session = await canvas.findByLabelText('Saved session');
    await waitFor(() => expect(within(session).getAllByRole('option').length).toBeGreaterThan(1));
    await userEvent.selectOptions(session, 'b2000000-0000-4000-8000-000000000001');
    await waitFor(async () => expect(await canvas.findByRole('heading', { name: 'Ask with evidence' })).toBeVisible());
    await waitFor(() => expect(canvas.queryAllByRole('alert')).toHaveLength(0));
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const RagAuthoring: Story = {
  name: '17 · RAG authoring', parameters: route('RAG'),
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await waitFor(() => expect(canvas.getByRole('button', { name: 'Import documents & build index' })).toBeEnabled());
    await userEvent.click(canvas.getByRole('button', { name: 'Import documents & build index' }));
    await userEvent.selectOptions(canvas.getByLabelText('Knowledge base', { exact: true }), '60000000-0000-4000-8000-000000000051');
    await userEvent.type(canvas.getByLabelText('Document title'), 'Storybook source note');
    await userEvent.type(canvas.getByLabelText('Document text'), 'A synthetic note demonstrating pinned lexical index membership.');
    await userEvent.click(canvas.getByRole('button', { name: 'Build lexical index' }));
    await waitFor(() => expect(canvas.getByText(/Index r7 ready/)).toBeVisible());
    await userEvent.type(canvas.getByPlaceholderText('Search indexed knowledge chunks…'), 'membership');
    await userEvent.click(canvas.getByRole('button', { name: 'Run query' }));
    await waitFor(() => expect(canvas.getAllByText('A synthetic note demonstrating pinned lexical index membership.').length).toBeGreaterThan(0));
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
export const ContextAuthoring: Story = {
  name: '18 · Context authoring', parameters: route('Context Lab'),
  play: async ({ canvasElement, parameters }) => {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByRole('button', { name: 'New context recipe' }));
    await userEvent.type(canvas.getByLabelText('Recipe name'), 'Storybook grounded assistant');
    await userEvent.type(canvas.getByLabelText('System instruction'), 'Use supplied source evidence.');
    await userEvent.type(canvas.getByLabelText('Evidence template'), 'This recipe exists only in the demo session.');
    await userEvent.type(canvas.getByLabelText('Question template'), 'What is the source?');
    await userEvent.click(canvas.getByRole('button', { name: 'Save context recipe' }));
    await waitFor(() => expect(canvas.getByRole('button', { name: 'Compile context recipe' })).toBeEnabled());
    await userEvent.click(canvas.getByRole('button', { name: 'Compile context recipe' }));
    await expect(canvas.findByLabelText('Exact compiled prompt')).resolves.toHaveTextContent('This recipe exists only in the demo session.');
    await expect(demoRequests.filter(request => request.status >= 400)).toHaveLength(0);
    canvasElement.dataset.demoVerified = 'passed'; canvasElement.dataset.demoRoute = parameters.demoRoute;
  },
};
