import { useState } from 'react';
import type { Meta, StoryObj } from '@storybook/react-vite';
import { expect, userEvent } from 'storybook/test';
import { TeacherChoice } from '../components/models/TeacherChoice';
import type { ModelTerms, TeacherOption } from '../api/model-spec';

/** Synthetic models at an address that does not exist. */
const RECEIVES: TeacherOption['receives'] = ['description', 'rules', 'labels', 'examples'];
const UNKNOWN: ModelTerms = { reviewed: false, license: '', license_link: '', link: '', checked_on: null, open: 'unknown', learns_from_prompts: 'unknown', limits_training: 'unknown' };
const CLEAR: ModelTerms = { ...UNKNOWN, reviewed: true, license: 'Apache License 2.0', license_link: 'https://example.test/license', link: 'https://example.test/license', checked_on: '2026-12-27', open: 'yes', learns_from_prompts: 'no', limits_training: 'no' };
const LIMITED: ModelTerms = { ...CLEAR, license: 'Example Open License', link: 'https://example.test/terms', learns_from_prompts: 'yes', limits_training: 'yes' };
const WRITER: TeacherOption = { id: 'writer', where: 'outside', name: 'Example Writer', provider: 'api.provider.example', host: 'api.provider.example', receives: RECEIVES, terms: UNKNOWN };
const FREE: TeacherOption = { id: 'free', where: 'outside', name: 'Example Free', provider: 'Example Gateway', host: 'gateway.example', receives: RECEIVES, terms: LIMITED };

function Choice({ start = '', outside, local }: { start?: string; outside: TeacherOption[]; local: { id: string; name: string }[] | null }) {
  const [value, setValue] = useState(start);
  return <TeacherChoice value={value} onChange={setValue} outside={outside} local={local} localTerms={{ near: CLEAR }} />;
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
  await expect(canvas.getByText(/We do not know whether api.provider.example keeps/)).toBeVisible();
} };
export const SeveralModels: Story = { args: { start: 'free', outside: [WRITER, FREE], local: [{ id: 'near', name: 'Example 1B' }, { id: 'nearer', name: 'Example 3B' }] }, play: async ({ canvas }) => {
  await expect(canvas.getByText(/may keep what it receives and learn from it/)).toBeVisible();
  await expect(canvas.getByText(/do not allow using its answers/)).toBeVisible();
  await expect(canvas.getByRole('link', { name: 'Read the terms' })).toHaveAttribute('href', 'https://example.test/terms');
  await userEvent.selectOptions(canvas.getByRole('combobox'), 'writer');
  await expect(canvas.getByText(/We do not know whether api.provider.example keeps/)).toBeVisible();
} };
export const OnlyThisComputer: Story = { args: { start: 'this_computer', outside: [], local: [] }, play: async ({ canvas }) => {
  await expect(canvas.getByRole('radio')).toBeChecked();
  await expect(canvas.getByText(/no chat model on this computer yet/)).toBeVisible();
} };
/** Before a build starts: a model here with a license somebody read, and one nobody did. */
export const TermsOfModelsHere: Story = { args: { start: 'this_computer', local: [{ id: 'near', name: 'Example 1B' }, { id: 'nearer', name: 'Example 3B' }] }, play: async ({ canvas }) => {
  await expect(canvas.getByText('No training limits found')).toBeVisible();
  await expect(canvas.getByText('Terms not checked')).toBeVisible();
  await expect(canvas.getByText(/There may be limits, so read them first/)).toBeVisible();
} };
