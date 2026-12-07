import type { StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, waitFor, within } from 'storybook/test';
import screens from './Screens.stories';
import { mlResponses } from './ml-fixtures';

const runId = '30000000-0000-4000-8000-000000000001';
const meta = {
  ...screens, title: 'ModelAnvil/Actions/Deploy from a training run',
  parameters: { demoRoute: `#training?tab=history&run=${runId}`, demoHeading: 'Fine-tune', demoApiPath: '/api/v1/training-runs/' },
  beforeEach(context: Parameters<typeof screens.beforeEach>[0]) {
    screens.beforeEach(context);
    const versions = mlResponses['/api/v1/model-versions/'] as { id: number; model_version_id: string }[];
    const runs = (mlResponses['/api/v1/training-runs/'] as Record<string, unknown>[]).map(run => run.run_id === runId
      ? { ...run, output_model_version_uuid: versions.find(version => version.id === run.output_model_version)?.model_version_id } : run);
    context.msw.use(
      http.get('/api/v1/training-runs/', () => HttpResponse.json({ results: runs, next: null })),
      http.get('/api/v1/dataset-revisions/', () => HttpResponse.json({ results: mlResponses['/api/v1/dataset-revisions/'], next: null })),
      http.get('/api/v1/deployments/', () => HttpResponse.json({ results: [] })),
    );
  },
};
export default meta;
type Story = StoryObj<typeof meta>;

export const DeployCard: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const card = within(await canvas.findByRole('region', { name: 'Use it from your apps' }));
    await waitFor(() => expect(card.getByRole('button', { name: 'Deploy' })).toBeEnabled());
    await expect(card.getByLabelText('Deployment name')).toHaveValue('anvil-assistant');
    canvasElement.dataset.demoVerified = 'passed';
  },
};
