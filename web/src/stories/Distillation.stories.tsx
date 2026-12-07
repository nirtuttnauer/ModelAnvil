import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';
import { demoRequests } from './demo-network';

const meta = {
  ...screens, title: 'ModelAnvil/Actions/Learn from a bigger model',
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const versions = (mlResponses['/api/v1/model-versions/'] as Record<string, unknown>[]).map(version => ({ ...version }));
    const roles: Record<number, 'student' | 'teacher'> = { 1: 'student', 2: 'teacher' };
    const names: Record<number, string> = { 1: 'SmolLM2 135M Instruct', 2: 'SmolLM2 1.7B Instruct' };
    const listed = versions.map(version => {
      const id = version.id as number;
      return roles[id] ? { ...version, model_name: names[id], revision_no: 1,
        capabilities: { ...(version.capabilities as object), distillation: roles[id] } } : version;
    });
    context.msw.use(
      http.get('/api/v1/model-versions/', () => HttpResponse.json({ results: listed, next: null })),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

async function openAdvanced(canvasElement: HTMLElement) {
  const canvas = within(canvasElement);
  await userEvent.click(await canvas.findByRole('button', { name: 'Advanced settings' }));
  const base = canvas.getByLabelText('Base model version', { exact: true });
  await waitFor(() => expect(within(base).getAllByRole('option').length).toBeGreaterThan(1));
  await userEvent.selectOptions(base, '1');
  return canvas;
}

export const ChooseTeacher: Story = {
  parameters: { demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const canvas = await openAdvanced(canvasElement);
    const panel = within(await canvas.findByRole('region', { name: /Learn from a bigger model/ }));
    await userEvent.click(panel.getByRole('checkbox', { name: /Use a teacher while training/ }));
    await expect(panel.getByLabelText('Teacher model')).toHaveValue('2');
    await userEvent.selectOptions(panel.getByLabelText('Temperature'), '4');
    await userEvent.click(panel.getByRole('button', { name: 'Mostly the teacher' }));
    await expect(panel.getByRole('img', { name: '80% teacher, 20% your examples' })).toBeVisible();
    await expect(panel.getByText(/Each step blends 80% matching the teacher/)).toBeVisible();
    expect(demoRequests.some(request => request.path === '/api/v1/training-runs/' && request.method === 'POST')).toBe(false);
    canvasElement.dataset.demoVerified = 'passed';
  },
};

export const TeacherCannotTrain: Story = {
  parameters: { demoRoute: '#training', demoHeading: 'Fine-tune', demoApiPath: '/api/v1/model-versions/' },
  play: async ({ canvasElement }) => {
    const canvas = await openAdvanced(canvasElement);
    await userEvent.selectOptions(canvas.getByLabelText('Base model version', { exact: true }), '2');
    const panel = within(await canvas.findByRole('region', { name: /Learn from a bigger model/ }));
    await expect(panel.getByRole('checkbox', { name: /Use a teacher while training/ })).toBeDisabled();
    await expect(panel.getByText(/Choose the 135M model to train/)).toBeVisible();
    canvasElement.dataset.demoVerified = 'passed';
  },
};
