import { apiRequest } from './client.ts';
import type { RecipeDefinition } from './recipes.ts';

export type PanelPlacement = 'overview' | 'evaluation' | 'recipes';

export interface PluginReview {
  tools: { name: string; description: string; parameters: Record<string, unknown>; boundary: string }[];
  recipes: { id: string; name: string; description: string; boundary: string }[];
  metrics: { id: string; name: string; description: string; kind: string; options: Record<string, unknown>; boundary: string }[];
  panels: { id: string; title: string; placement: PanelPlacement; height: number; boundary: string }[];
  permissions: string[];
}

export interface InstalledPlugin {
  id: string; name: string; version: string; description: string; author: string; license: string; homepage: string;
  enabled: boolean; source: 'bundled' | 'upload'; digest: string; installed_at: string; updated_at: string; review: PluginReview;
}

export interface CatalogPlugin {
  id: string; name: string; version: string; description: string; author: string; license: string;
  installed_version: string | null; digest: string; review: PluginReview;
}

export interface PluginListing {
  installed: InstalledPlugin[]; catalog: CatalogPlugin[]; code_execution: boolean; can_manage: boolean;
  limits: Record<string, number>;
}

interface Owner { plugin: string; plugin_name: string; version: string }
export interface Contributions {
  tools: (Owner & { name: string; description: string; parameters: Record<string, unknown> })[];
  recipes: (Owner & { id: string; name: string; description: string; recipe: RecipeDefinition })[];
  metrics: (Owner & { id: string; name: string; description: string; kind: string; options: Record<string, unknown> })[];
  panels: (Owner & { id: string; title: string; placement: PanelPlacement; height: number })[];
}

export interface PanelContent { plugin: string; version: string; id: string; title: string; height: number; csp: string; html: string }

export const PERMISSION_LABELS: Record<string, string> = {
  sandbox: 'Runs tool code in the offline Python sandbox',
  ui_panel: 'Shows panels in a sandboxed frame',
};

export const listPlugins = (token: string) => apiRequest<PluginListing>('/api/v1/plugins/', token);
export const pluginContributions = (token: string) => apiRequest<Contributions>('/api/v1/plugins/contributions/', token);
export const installBundled = (token: string, id: string) =>
  apiRequest<InstalledPlugin>('/api/v1/plugins/install/', token, { method: 'POST', body: JSON.stringify({ bundled: id }) });

export function installUpload(token: string, file: File) {
  const body = new FormData();
  body.append('file', file);
  return apiRequest<InstalledPlugin>('/api/v1/plugins/install/', token, { method: 'POST', body });
}

export const setPluginEnabled = (token: string, id: string, enabled: boolean) =>
  apiRequest<InstalledPlugin>(`/api/v1/plugins/${encodeURIComponent(id)}/${enabled ? 'enable' : 'disable'}/`, token, { method: 'POST' });
export const uninstallPlugin = (token: string, id: string) =>
  apiRequest<void>(`/api/v1/plugins/${encodeURIComponent(id)}/uninstall/`, token, { method: 'POST' });
export const loadPanel = (token: string, plugin: string, panel: string, signal?: AbortSignal) =>
  apiRequest<PanelContent>(`/api/v1/plugins/${encodeURIComponent(plugin)}/panels/${encodeURIComponent(panel)}/`, token, { signal });
export const testPluginTool = (token: string, plugin: string, tool: string, args: Record<string, unknown>) =>
  apiRequest<{ successful: boolean; content: string; status: string; wall_seconds?: number }>(
    `/api/v1/plugins/${encodeURIComponent(plugin)}/tools/${encodeURIComponent(tool)}/test/`, token, { method: 'POST', body: JSON.stringify({ arguments: args }) });

/** One-line summary of what a plugin adds, e.g. "2 tools · 1 recipe". */
export function contributionSummary(review: PluginReview): string {
  const parts: string[] = [];
  const add = (count: number, one: string, many: string) => { if (count) parts.push(`${count} ${count === 1 ? one : many}`); };
  add(review.tools.length, 'tool', 'tools');
  add(review.recipes.length, 'recipe', 'recipes');
  add(review.metrics.length, 'metric', 'metrics');
  add(review.panels.length, 'panel', 'panels');
  return parts.join(' · ') || 'Nothing';
}

/**
 * The document a panel frame renders. A Content-Security-Policy meta tag goes first in <head>, so it applies before
 * any plugin markup. The frame itself is sandboxed without allow-same-origin, so the panel gets an opaque origin.
 */
export function panelDocument(html: string, csp: string): string {
  const meta = `<meta http-equiv="Content-Security-Policy" content="${csp.replace(/"/g, '&quot;')}">`;
  const head = /<head(\s[^>]*)?>/i.exec(html);
  if (head) return html.slice(0, head.index + head[0].length) + meta + html.slice(head.index + head[0].length);
  return `<!doctype html><html><head>${meta}</head><body>${html}</body></html>`;
}

/** Messages a panel may send. Anything else is ignored. */
export function panelResize(data: unknown): number | null {
  if (!data || typeof data !== 'object') return null;
  const value = data as { type?: unknown; height?: unknown };
  if (value.type !== 'modelanvil:resize' || typeof value.height !== 'number' || !Number.isFinite(value.height)) return null;
  return Math.round(Math.min(800, Math.max(120, value.height)));
}

/** Default arguments for testing a tool from its schema: strings get a sample sentence, numbers 1, booleans false. */
export function sampleArguments(parameters: Record<string, unknown>): Record<string, unknown> {
  const properties = (parameters.properties ?? {}) as Record<string, { type?: string; enum?: unknown[] }>;
  const required = new Set((parameters.required ?? []) as string[]);
  const result: Record<string, unknown> = {};
  for (const [name, schema] of Object.entries(properties)) {
    if (!required.has(name)) continue;
    if (schema.enum?.length) result[name] = schema.enum[0];
    else if (schema.type === 'string') result[name] = name === 'pattern' ? '\\d+' : 'ModelAnvil plugins run offline. Version 1 adds 3 examples.';
    else if (schema.type === 'integer' || schema.type === 'number') result[name] = 1;
    else if (schema.type === 'boolean') result[name] = false;
    else if (schema.type === 'array') result[name] = [];
    else if (schema.type === 'object') result[name] = {};
  }
  return result;
}

/** Select value for a plugin metric in the suite scorer picker. */
export const pluginMetricValue = (plugin: string, metric: string) => `plugin:${plugin}/${metric}`;

/** Translate a scorer picker value into the suite request fields. The server freezes the plugin metric. */
export function scorerRequest(value: string): { scorer_type: string; scorer_config?: { plugin: string; metric: string } } {
  const match = /^plugin:([a-z][a-z0-9-]{1,47})\/([a-z][a-z0-9_-]{0,31})$/.exec(value);
  return match ? { scorer_type: 'plugin_metric', scorer_config: { plugin: match[1], metric: match[2] } } : { scorer_type: value };
}

/** Readable scorer name for a suite, including frozen plugin metrics. */
export function scorerLabel(type: string | undefined, config?: { plugin?: string; plugin_version?: string; metric?: { name?: string } } | null): string {
  if (type === 'plugin_metric' && config?.metric?.name) return `${config.metric.name} (${config.plugin} ${config.plugin_version ?? ''})`.replace(' )', ')');
  return ({ exact_match: 'Exact match', substring: 'Expected text appears in output', numeric_tolerance: 'Numeric tolerance' } as Record<string, string>)[type ?? ''] ?? type ?? 'Not reported';
}
