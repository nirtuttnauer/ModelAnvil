// Platform endpoints the screen stories reach on every page, recorded from a real install by
// scripts/capture_story_fixtures.py: plugins (three bundled ones installed through the API, one turned off), model
// storage, the staff picks list shipped with ModelAnvil, the Hugging Face connection, agent access (MCP), model builds,
// and the experimental exchange and home computers as a default install answers them (turned off).
import { recorded } from './recorded-data.ts';

const catalog = recorded.catalog as Record<string, unknown>;
// The capture runs through Django's test client; show the address a local install serves on instead.
const localhost = (value: unknown) => JSON.parse(JSON.stringify(value).replaceAll('http://testserver', 'http://127.0.0.1:8000'));
const captured = (path: string) => localhost(catalog[path]);

/** GET responses returned exactly as written (no list wrapping). */
export const platformResponses: Record<string, unknown> = {
  '/api/v1/plugins/': captured('/api/v1/plugins/'),
  '/api/v1/plugins/contributions/': captured('/api/v1/plugins/contributions/'),
  '/api/v1/chat-presets/': [],
  '/api/v1/chat-examples/': [],
  '/api/v1/conversation-test-sets/': [],
  '/api/v1/model-imports/storage/': captured('/api/v1/model-imports/storage/'),
  '/api/v1/model-imports/staff-picks/': captured('/api/v1/model-imports/staff-picks/'),
  '/api/v1/hub-connection/': captured('/api/v1/hub-connection/'),
  '/api/v1/agent-access/': captured('/api/v1/agent-access/'),
  '/api/v1/agent-access/grants/': captured('/api/v1/agent-access/grants/'),
  '/api/v1/agent-access/servers/': captured('/api/v1/agent-access/servers/'),
  '/api/v1/model-builds/': captured('/api/v1/model-builds/'),
  '/api/v1/built-models/': { results: [], more_available: false },
  '/api/v1/exchange/': captured('/api/v1/exchange/'),
  '/api/v1/home-computers/': captured('/api/v1/home-computers/'),
  '/api/v1/home-computers/phones/': captured('/api/v1/home-computers/phones/'),
};

/** POST responses, keyed by path. Storybook has no live server, so live teamwork answers as turned off. */
export const platformActions: Record<string, unknown> = {
  '/api/v1/live/ticket/': captured('POST /api/v1/live/ticket/'),
};
