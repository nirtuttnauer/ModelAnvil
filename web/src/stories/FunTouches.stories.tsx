import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, waitFor, within } from 'storybook/test';
import { http, HttpResponse } from 'msw';
import { ArenaLeaderboard } from '../components/evaluation/ArenaLeaderboard';
import { SmallWinBanner } from '../components/delight/Celebration';
import { setFunPref } from '../components/delight/useFun';
import '../design-system/index.css';
import './data-inspector-stories.css';

// Fictional models and votes for UI testing only.
const models = [
  { id: 'demo-slm', name: 'Support SLM 360M · Demo', format: 'gguf', load_tested: true, chat_template: 'chatml', training_run_id: '30000000-0000-4000-8000-000000000001' },
  { id: 'demo-big', name: 'General 8B · Demo', format: 'gguf', load_tested: true, chat_template: 'chatml', training_run_id: null },
];
const arena = { votes: 9, method: { rating: 'elo', start: 1000, k: 32, provisional_below: 5 }, models: [
  { rank: 1, model: 'demo-slm', name: models[0].name, rating: 1046, battles: 9, wins: 6, losses: 3, ties: 0, neither: 0, win_rate: 0.67, provisional: false, head_to_head: [{ model: 'demo-big', name: models[1].name, battles: 9, score: 0.67 }] },
  { rank: 2, model: 'demo-big', name: models[1].name, rating: 954, battles: 9, wins: 3, losses: 6, ties: 0, neither: 0, win_rate: 0.33, provisional: false, head_to_head: [{ model: 'demo-slm', name: models[0].name, battles: 9, score: 0.33 }] },
] };
const handlers = (board: typeof arena) => [
  http.get('/api/v1/chat-comparisons/leaderboard/', () => HttpResponse.json(board)),
  http.get('/api/v1/inference/models/', () => HttpResponse.json({ data: models })),
];

const meta = {
  title: 'ModelAnvil/Components/Fun touches', component: ArenaLeaderboard,
  args: { token: 'storybook-demo-only' },
  beforeEach({ parameters }) {
    document.documentElement.dataset.theme = parameters.demoTheme ?? 'light';
    localStorage.removeItem('modelanvil_celebrated');
    setFunPref('fun', parameters.fun !== false);
    return () => setFunPref('fun', true);
  },
  decorators: [(Story) => <div className="data-story-canvas"><p className="muted">DEMO · Fictional models and votes</p><Story /></div>],
  parameters: { layout: 'fullscreen', msw: { handlers: handlers(arena) } },
} satisfies Meta<typeof ArenaLeaderboard>;
export default meta;
type Story = StoryObj<typeof meta>;

/** A fine-tuned small model winning most blind votes against a stock big model. */
export const ArenaGiantSlayer: Story = { play: async ({ canvasElement }) => {
  await waitFor(async () => expect(await within(canvasElement).findByText('Support SLM 360M · Demo beat General 8B · Demo in blind votes')).toBeVisible());
  canvasElement.dataset.demoVerified = 'passed';
} };
export const ArenaGiantSlayerDark: Story = { ...ArenaGiantSlayer, parameters: { demoTheme: 'dark' } };
export const FunOff: Story = { parameters: { fun: false }, play: async ({ canvasElement }) => {
  const canvas = within(canvasElement);
  await waitFor(async () => expect(await canvas.findByRole('table')).toBeVisible());
  await expect(canvas.queryByText('Small but mighty')).not.toBeInTheDocument();
  canvasElement.dataset.demoVerified = 'passed';
} };
export const PlayfulEmptyArena: Story = { parameters: { msw: { handlers: handlers({ ...arena, votes: 0, models: [] }) } }, play: async ({ canvasElement }) => {
  await waitFor(async () => expect(await within(canvasElement).findByText('The arena is empty')).toBeVisible());
  canvasElement.dataset.demoVerified = 'passed';
} };
export const PlainEmptyArena: Story = { parameters: { fun: false, msw: { handlers: handlers({ ...arena, votes: 0, models: [] }) } }, play: async ({ canvasElement }) => {
  await waitFor(async () => expect(await within(canvasElement).findByText('No votes yet')).toBeVisible());
  canvasElement.dataset.demoVerified = 'passed';
} };
/** The banner the small vs big comparison shows when the small model keeps up. */
export const ShowdownWin: Story = {
  render: () => <SmallWinBanner id="storybook-showdown" title="Support SLM 360M · Demo answered faster than General 8B · Demo" detail="92% of its answers were judged as good, and it replied 4.3× faster, with no API bill." />,
  play: async ({ canvasElement }) => {
    await expect(within(canvasElement).getByText('Small but mighty')).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
