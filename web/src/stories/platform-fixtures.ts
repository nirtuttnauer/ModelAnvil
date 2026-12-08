// Demo data for the platform endpoints (and raw-list endpoints) the screen stories reach on every page: plugins, chat presets,
// model storage and staff picks, the Hugging Face connection, and agent access (MCP). Synthetic values only.
import type { Contributions, PluginListing, PluginReview } from '../api/plugins';
import type { AgentAccessInfo, RemoteServerList } from '../api/agent-access';
import type { StaffPicks } from '../api/model-hub';

const at = '2026-12-01T09:30:00Z';
const review = (part: Partial<PluginReview>): PluginReview => ({ tools: [], recipes: [], metrics: [], panels: [], training_presets: [], permissions: [], ...part });
const tool = (name: string, description: string) => ({ name, description, parameters: { type: 'object', properties: {} }, boundary: 'sandbox' });
const author = { author: 'ModelAnvil examples', license: 'Apache-2.0' };
const slmPresets = review({ training_presets: [
  { id: 'tiny-chat-sft', name: 'Tiny chat SFT', description: 'Full fine-tune for models under 500M parameters.', recipe: 'sft', steps: 300, learning_rate: 0.0002, boundary: 'data' },
  { id: 'laptop-qlora', name: 'Laptop QLoRA', description: '4-bit adapter training that fits in 8 GB.', recipe: 'qlora', steps: 400, learning_rate: 0.0002, boundary: 'data' },
] });
const hygiene = review({ tools: [tool('find_pii', 'Find emails, phone numbers and IDs in rows.'), tool('find_duplicates', 'Group near-duplicate rows.')], recipes: [{ id: 'strip-email-boilerplate', name: 'Strip email boilerplate', description: 'Remove signatures and quoted replies, drop thin rows.', boundary: 'data' }], permissions: ['sandbox'] });
const calculator = review({ tools: [tool('calculate', 'Exact arithmetic on an expression.'), tool('convert_units', 'Convert between units.')], permissions: ['sandbox'] });

const plugins: PluginListing = {
  installed: [
    { id: 'slm-presets', name: 'SLM training presets', version: '1.0.0', description: 'Tested starting points for fine-tuning small language models (under 4B parameters) on a laptop or a single GPU.', ...author, homepage: '', enabled: true, source: 'bundled', digest: 'sha256:5f1c0d2a', installed_at: at, updated_at: at, review: slmPresets },
    { id: 'dataset-hygiene', name: 'Dataset hygiene', version: '1.0.0', description: 'Find personal data and near-duplicate rows before you fine-tune, and a recipe that strips boilerplate and drops thin rows.', ...author, homepage: '', enabled: true, source: 'bundled', digest: 'sha256:9a4be871', installed_at: at, updated_at: at, review: hygiene },
    { id: 'calculator', name: 'Calculator', version: '1.0.0', description: 'Exact arithmetic and unit conversion for small chat models, which are often wrong at maths.', ...author, homepage: '', enabled: false, source: 'bundled', digest: 'sha256:2c77e019', installed_at: at, updated_at: at, review: calculator },
  ],
  catalog: [
    { id: 'text-toolkit', name: 'Text toolkit', version: '1.0.0', description: 'Gives chat models exact word counts and pattern search, and adds a recipe that cleans short support notes into a dataset.', ...author, installed_version: null, digest: 'sha256:7e0a51c4', review: review({ tools: [tool('count_words', 'Count words exactly.'), tool('find_pattern', 'Search text with a pattern.')], recipes: [{ id: 'clean-support-notes', name: 'Clean support notes', description: 'Turn short support notes into a dataset.', boundary: 'data' }], permissions: ['sandbox'] }) },
    { id: 'qa-metrics', name: 'QA metrics', version: '1.0.0', description: 'Forgiving scorers for question answering: lenient match, token F1, keyword coverage and JSON fields.', ...author, installed_version: null, digest: 'sha256:c3d9f2b8', review: review({ metrics: [{ id: 'token-f1', name: 'Token F1', description: 'Word overlap between answer and reference.', kind: 'python', options: {}, boundary: 'sandbox' }], panels: [{ id: 'playground', title: 'Metric playground', placement: 'evaluation', height: 320, boundary: 'panel' }], permissions: ['ui_panel'] }) },
    { id: 'training-planner', name: 'Training planner', version: '1.0.0', description: 'Estimate GPU memory and time before you fine-tune, and preview how a conversation looks in common chat templates.', ...author, installed_version: null, digest: 'sha256:0b8e6a3f', review: review({ panels: [{ id: 'memory-planner', title: 'Memory planner', placement: 'training', height: 360, boundary: 'panel' }], permissions: ['ui_panel'] }) },
    { id: 'slm-presets', name: 'SLM training presets', version: '1.0.0', description: 'Tested starting points for fine-tuning small language models.', ...author, installed_version: '1.0.0', digest: 'sha256:5f1c0d2a', review: slmPresets },
  ],
  code_execution: true, can_manage: true, limits: { max_upload_bytes: 5_000_000, max_installed: 50 },
};
const contributions: Contributions = { tools: [], recipes: [], metrics: [], panels: [], training_presets: [] };

const staffPicks: StaffPicks = {
  reviewed: '2026-12-01', note: 'Picked for laptops and single GPUs. Synthetic demo list.',
  collections: [
    { id: 'everyday', title: 'Everyday chat', description: 'Good all-rounders that answer well on a laptop.' },
    { id: 'finetune', title: 'Best to fine-tune', description: 'Small bases that learn a task from a few hundred examples.' },
  ],
  picks: [
    { repo_id: 'HuggingFaceTB/SmolLM2-360M-Instruct', name: 'SmolLM2 360M', publisher: 'Hugging Face', collection: 'finetune', summary: 'Tiny, fast and easy to fine-tune on a CPU.', parameters: 362_000_000, context_length: 8192, license: 'apache-2.0', task: 'text-generation', tags: ['Fast', 'CPU friendly'], recommended_format: 'safetensors', featured: true },
    { repo_id: 'Qwen/Qwen3-0.6B', name: 'Qwen3 0.6B', publisher: 'Qwen', collection: 'finetune', summary: 'Strong reasoning for its size, with a thinking mode.', parameters: 600_000_000, context_length: 32768, license: 'apache-2.0', task: 'text-generation', tags: ['Reasoning', 'Tools'], recommended_format: 'safetensors' },
    { repo_id: 'google/gemma-3-1b-it', name: 'Gemma 3 1B', publisher: 'Google', collection: 'everyday', summary: 'Clear writing and good instruction following.', parameters: 1_000_000_000, context_length: 32768, license: 'gemma', gated: true, task: 'text-generation', tags: ['Writing'], recommended_format: 'gguf', gguf_repo: 'ggml-org/gemma-3-1b-it-GGUF' },
    { repo_id: 'meta-llama/Llama-3.2-3B-Instruct', name: 'Llama 3.2 3B', publisher: 'Meta', collection: 'everyday', summary: 'A capable chat model that still fits in 8 GB.', parameters: 3_200_000_000, context_length: 131072, license: 'llama3.2', gated: true, task: 'text-generation', tags: ['Long context'], recommended_format: 'gguf' },
  ],
};

const agentInfo: AgentAccessInfo = {
  mcp_url: 'http://127.0.0.1:8000/mcp/', authorization_server: 'http://127.0.0.1:8000/',
  scopes: [
    { name: 'models:read', label: 'See models and runs', description: 'List models, datasets and training runs.', requested: false, allowed: true, role: 'viewer' },
    { name: 'training:write', label: 'Start training', description: 'Start and stop fine-tuning runs.', requested: false, allowed: true, role: 'editor' },
  ],
  tools: [
    { name: 'list_models', title: 'List models', scope: 'models:read', description: 'Models in the project.', read_only: true, destructive: false },
    { name: 'start_training', title: 'Start training', scope: 'training:write', description: 'Start a fine-tuning run.', read_only: false, destructive: false },
  ],
};
const servers: RemoteServerList = { results: [], can_manage: true, limit: 10, tool_limit: 64, callback_url: 'http://127.0.0.1:8000/api/v1/agent-access/servers/callback/' };

/** GET responses returned exactly as written (no list wrapping). */
export const platformResponses: Record<string, unknown> = {
  '/api/v1/plugins/': plugins,
  '/api/v1/plugins/contributions/': contributions,
  '/api/v1/chat-presets/': [],
  '/api/v1/chat-examples/': [],
  '/api/v1/conversation-test-sets/': [],
  '/api/v1/model-imports/storage/': { filesystem: true, free_bytes: 182_000_000_000, total_bytes: 512_000_000_000, models_bytes: 6_400_000_000, partial_bytes: 0, partial_files: 0 },
  '/api/v1/model-imports/staff-picks/': staffPicks,
  '/api/v1/hub-connection/': { connected: false, source: null, username: null, organizations: [], token_name: null, token_role: null, token_hint: null, verified_at: null, needs_reconnect: false, can_manage: true },
  '/api/v1/agent-access/': agentInfo,
  '/api/v1/agent-access/grants/': { results: [] },
  '/api/v1/agent-access/servers/': servers,
};
