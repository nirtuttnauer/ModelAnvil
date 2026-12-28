import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, waitFor, within } from 'storybook/test';
import { BuildNotices } from '../components/shell/BuildNotices';
import '../design-system/index.css';
import '../app.css';

const url = '/api/v1/build-notices/';
const meta = {
  title: 'ModelAnvil/Shell/Build notices', component: BuildNotices, args: { token: 'story' },
  decorators: [Story => <main style={{ maxWidth: 340, padding: 16 }}><h1 style={{ fontSize: 16 }}>Appearance</h1><Story /></main>],
} satisfies Meta<typeof BuildNotices>;
export default meta;
type Story = StoryObj<typeof meta>;

export const InTheDesktopApp: Story = {
  beforeEach({ msw }) {
    let enabled = true;
    msw.use(http.get(url, () => HttpResponse.json({ available: true, enabled })),
      http.put(url, async ({ request }) => { enabled = (await request.json() as { enabled: boolean }).enabled; return HttpResponse.json({ available: true, enabled }); }));
  },
  async play({ canvasElement }) {
    const group = within(await within(canvasElement).findByRole('group'));
    await userEvent.click(group.getAllByRole('button')[1]);
    await waitFor(() => expect(group.getAllByRole('button')[1]).toHaveAttribute('aria-pressed', 'true'));
  },
};

export const ChangeRefused: Story = {
  beforeEach({ msw }) {
    msw.use(http.get(url, () => HttpResponse.json({ available: true, enabled: true })),
      http.put(url, () => HttpResponse.json({ error: { code: 'permission_denied', message: 'Your role can view this, not change it.' } }, { status: 403 })));
  },
  async play({ canvasElement }) {
    const canvas = within(canvasElement), group = within(await canvas.findByRole('group'));
    await userEvent.click(group.getAllByRole('button')[1]);
    await expect(await canvas.findByRole('alert')).toHaveTextContent('Your role can view this');
    await expect(group.getAllByRole('button')[0]).toHaveAttribute('aria-pressed', 'true');
  },
};

export const InABrowser: Story = {
  beforeEach({ msw }) { msw.use(http.get(url, () => HttpResponse.json({ available: false, enabled: false }))); },
  async play({ canvasElement }) { await new Promise(done => setTimeout(done, 200)); await expect(within(canvasElement).queryByRole('group')).toBeNull(); },
};
