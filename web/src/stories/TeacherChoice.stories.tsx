import { useState } from 'react';
import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, userEvent } from 'storybook/test';
import { TeacherChoice } from '../components/models/TeacherChoice';
import type { TeacherOption } from '../api/model-spec';

/** Synthetic models at an address that does not exist. */
const RECEIVES: TeacherOption['receives'] = ['description', 'rules', 'labels', 'examples'];
const WRITER: TeacherOption = { id: 'writer', where: 'outside', name: 'Example Writer', provider: 'api.provider.example', host: 'api.provider.example', receives: RECEIVES, prompt_use: 'unknown' };
const FREE: TeacherOption = { id: 'free', where: 'outside', name: 'Example Free', provider: 'Example Gateway', host: 'gateway.example', receives: RECEIVES, prompt_use: 'may_learn' };

function Choice({ start = '', outside, local }: { start?: string; outside: TeacherOption[]; local: { id: string; name: string }[] | null }) {
  const [value, setValue] = useState(start);
  return <TeacherChoice value={value} onChange={setValue} outside={outside} local={local} />;
}
const meta = {
  title: 'ModelAnvil/Actions/Teacher choice', component: Choice, args: { outside: [WRITER], local: [{ id: 'near', name: 'Example 1B' }] },
  decorators: [Story => <main style={{ maxWidth: 640, padding: 16 }}><h1 className="visually-hidden">Teacher</h1><Story /></main>],
} satisfies Meta<typeof Choice>;
export default meta;
type Story = StoryObj<typeof meta>;

/** One outside model is still a question, nothing is chosen for the person, and the keyboard alone can answer. */
export const OneOutsideModel: Story = { play: async ({ canvas }) => {
  const [near, far] = canvas.getAllByRole('radio');
  await expect(near).not.toBeChecked(); await expect(far).not.toBeChecked();
  await expect(canvas.queryByText('api.provider.example receives:')).toBeNull();
  await userEvent.tab(); await userEvent.keyboard(' '); await expect(near).toBeChecked();
  await userEvent.keyboard('{ArrowDown}'); await expect(far).toBeChecked();
  await expect(canvas.getByText('api.provider.example receives:')).toBeVisible();
  await expect(canvas.getByText(/We do not know whether/)).toBeVisible();
} };
export const SeveralModels: Story = { args: { start: 'free', outside: [WRITER, FREE], local: [{ id: 'near', name: 'Example 1B' }, { id: 'nearer', name: 'Example 3B' }] }, play: async ({ canvas }) => {
  await expect(canvas.getByText(/may keep what it receives and learn from it/)).toBeVisible();
  await userEvent.selectOptions(canvas.getByRole('combobox'), 'writer');
  await expect(canvas.getByText(/We do not know whether/)).toBeVisible();
} };
export const OnlyThisComputer: Story = { args: { start: 'this_computer', outside: [], local: [] }, play: async ({ canvas }) => {
  await expect(canvas.getByRole('radio')).toBeChecked();
  await expect(canvas.getByText(/no chat model on this computer yet/)).toBeVisible();
} };
