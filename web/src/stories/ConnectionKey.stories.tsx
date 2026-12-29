import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within } from 'storybook/test';
import { ConnectionKeyPanel, type Connection } from '../components/shell/ConnectionKey';
import '../design-system/index.css';
import '../app.css';

const url = '/api/v1/desktop/key/';
const connections = (results: Connection['result'][]): Connection[] => [
  { kind: 'Hugging Face account', name: 'dana-levi' }, { kind: 'Connected tool server', name: 'Issue tracker' }, { kind: 'Home computer', name: 'Study' },
].map((row, index) => ({ ...row, result: results[index] }));
const before = { can_change: true, under_way: false, restart_needed: false, connections: connections(['moved', 'moved', 'moved']) };
const meta = {
  title: 'ModelAnvil/Shell/Key for saved connections', component: ConnectionKeyPanel, args: { token: 'story' },
  decorators: [Story => <main style={{ maxWidth: 640, padding: 24 }}><h2>Key for saved connections</h2><Story /></main>],
} satisfies Meta<typeof ConnectionKeyPanel>;
export default meta;
type Story = StoryObj<typeof meta>;

export const Changed: Story = {
  beforeEach({ msw }) {
    msw.use(http.get(url, () => HttpResponse.json(before)),
      http.post(url, () => HttpResponse.json({ finished: true, restart: true, connections: before.connections, identity: null })));
  },
  async play({ canvasElement }) {
    const canvas = within(canvasElement);
    await expect(await canvas.findByText('Hugging Face account: dana-levi')).toBeVisible();
    await userEvent.click(canvas.getByRole('button', { name: 'Change the key' }));
    await expect(await canvas.findAllByText('Moved')).toHaveLength(3);
    await expect(canvas.getByRole('button', { name: 'Restart now' })).toBeEnabled();
  },
};

export const OneCannotBeOpened: Story = {
  beforeEach({ msw }) {
    msw.use(http.get(url, () => HttpResponse.json(before)),
      http.post(url, () => HttpResponse.json({ finished: false, restart: false, connections: connections(['moved', 'failed', 'busy']), identity: null })));
  },
  async play({ canvasElement }) {
    const canvas = within(canvasElement);
    await userEvent.click(await canvas.findByRole('button', { name: 'Change the key' }));
    await expect(await canvas.findByRole('button', { name: 'Finish the change' })).toBeEnabled();
    await expect(canvas.getByText('Can’t be opened')).toBeVisible();
  },
};
