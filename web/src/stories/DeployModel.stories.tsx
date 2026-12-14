import type { Meta, StoryObj } from '@storybook/react-vite';
import { http, HttpResponse } from 'msw';
import { expect, userEvent, within, waitFor } from 'storybook/test';
import { DeployModel } from '../components/deploy/DeployModel';
import { setActiveProjectId } from '../api/client';
import type { Deployment } from '../api/deployments';
import '../design-system/index.css';
import './storybook.css';

const trained = '10000000-0000-4000-8000-0000000000a2', earlier = '10000000-0000-4000-8000-0000000000a1';
const at = (minutes: number) => new Date(Date.UTC(2026, 11, 7, 9, 30) - minutes * 60000).toISOString();
function deployment(version: string, history: Deployment['history']): Deployment {
  const current = version === trained ? { model_name: 'Support triage', revision_no: 2 } : { model_name: 'Support triage', revision_no: 1 };
  return { deployment_id: 'd1', name: 'support-triage', model: 'support-triage', model_version_id: version, model_version: version === trained ? 2 : 1,
    ...current, system_prompt: '', temperature: null, max_tokens: 128, history, can_roll_back: history.length > 1,
    created_at: at(600), updated_at: at(0) };
}
const v1 = { model_version_id: earlier, model_name: 'Support triage', revision_no: 1, action: 'deploy' as const, actor: '1', at: at(600) };
const v2 = { model_version_id: trained, model_name: 'Support triage', revision_no: 2, action: 'deploy' as const, actor: '1', at: at(0) };

const meta = {
  title: 'ModelAnvil/Actions/Deploy a trained model',
  component: DeployModel,
  args: { token: 'session', modelVersionId: trained, modelLabel: 'Support triage' },
  decorators: [Story => { setActiveProjectId('demo-project'); return <main style={{ padding: 24, maxWidth: 1040 }}><Story /></main>; }],
  beforeEach({ msw, parameters }) {
    let current: Deployment[] = parameters.deployState === 'replace' ? [deployment(earlier, [v1])] : [];
    msw.use(
      http.get('/api/v1/deployments/', () => HttpResponse.json({ results: current })),
      http.post('/api/v1/deployments/', async () => {
        const next = deployment(trained, current.length ? [v2, v1] : [v2]);
        current = [next];
        return HttpResponse.json(next, { status: 201 });
      }),
      http.post('/api/v1/api-keys/', () => HttpResponse.json({ id: 'k1', name: 'Connected app', secret: 'ma_live_demo_only_3f9c2b' }, { status: 201 })),
    );
  },
} satisfies Meta<typeof DeployModel>;
export default meta;
type Story = StoryObj<typeof meta>;

export const FirstDeploy: Story = {
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const name = await canvas.findByLabelText('Deployment name');
    await waitFor(() => expect(name).toHaveValue('support-triage'));
    await expect(canvas.getByText('Creates the name. Apps can call it right away.')).toBeVisible();
    await userEvent.click(canvas.getByRole('button', { name: 'Deploy' }));
    await expect(await canvas.findByText('Live as support-triage')).toBeVisible();
    await expect(canvas.getByText(/model="support-triage"/)).toBeVisible();
    await userEvent.click(canvas.getByRole('button', { name: 'Create a key for this project' }));
    await expect(await canvas.findByText(/api_key="ma_live_demo_only_3f9c2b"/)).toBeVisible();
  },
};

export const ReplaceWithNewerModel: Story = {
  parameters: { deployState: 'replace' },
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    await waitFor(() => expect(canvas.getByLabelText('Deployment name')).toHaveValue('support-triage'));
    await expect(await canvas.findByRole('button', { name: 'Replace v1' })).toBeVisible();
    await expect(canvas.getByText(/support-triage serves Support triage v1 now/)).toBeVisible();
    await userEvent.click(canvas.getByRole('button', { name: 'Replace v1' }));
    await expect(await canvas.findByRole('button', { name: 'Roll back to the previous model' })).toBeVisible();
    await expect(canvas.getByText('Deployed Support triage v2')).toBeVisible();
  },
};
