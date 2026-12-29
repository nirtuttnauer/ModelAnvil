import { memoryBytes, type HardwareTarget } from './model-hardware.ts';
import { t, tp, type MessageKey } from '../i18n/index.ts';
import { picks } from '../i18n/messages/areas/picks.ts';

/** One Hugging Face listing as returned by /api/v1/model-imports/search/. */
export interface HubModel {
  repo_id: string; revision: string | null; task: string | null; license: string | null; gated: boolean; private?: boolean;
  downloads: number | null; likes: number | null; architecture: string | null; parameters: number | null;
  context_length: number | null; formats: string[]; quantizations: string[]; gguf_files: number;
  gguf_variants?: { quantization: string; filename: string }[];
  base_model: string | null; last_modified: string | null;
}

export interface StaffPick {
  repo_id: string; name: string; publisher: string; collection: string; summary: string; parameters: number;
  effective_parameters?: number; context_length?: number; license: string; gated?: boolean; task: string;
  tags: string[]; recommended_format: 'safetensors' | 'gguf' | 'mlx'; gguf_repo?: string; featured?: boolean;
}
export interface StaffPicks { reviewed: string; note: string; collections: { id: string; title: string; description: string }[]; picks: StaffPick[] }

/** Tags of the recommended models that the page acts on, as the server sends them. */
export const TAG_ACCESS = 'Access required', TAG_TRAINS = 'Ready to train';
const PICK_KEYS = new Map(Object.entries(picks).map(([key, row]) => [row[0], key as MessageKey]));
/** A text about a recommended model in the reader's language. The server sends English; a text not in the list stays as sent. */
export function pickText(text: string): string {
  const key = PICK_KEYS.get(text);
  return key ? t(key) : text;
}

export interface HubFilters { task: string; size: string; format: string; license: string; sort: string; fits: boolean }
export const EMPTY_FILTERS: HubFilters = { task: '', size: '', format: '', license: '', sort: '', fits: false };

/** A filter option whose label follows the interface language. */
function option(value: string, key: MessageKey) { return { value, get label() { return t(key); } }; }
/** A filter option whose label is a product or licence name and stays as written. */
const named = (value: string, label: string) => ({ value, label });
export const TASK_OPTIONS = [
  option('', 'hub.task.any'), option('text-generation', 'hub.task.text'), option('image-text-to-text', 'hub.task.vision'),
  option('feature-extraction', 'hub.task.embeddings'), option('text-classification', 'hub.task.classification'),
  option('automatic-speech-recognition', 'hub.task.stt'), option('text-to-speech', 'hub.task.tts'),
];
export const SIZE_OPTIONS = [
  option('', 'hub.size.any'), option('tiny', 'hub.size.tiny'), named('small', '1–4B'),
  named('medium', '4–14B'), option('large', 'hub.size.large'),
];
export const FORMAT_OPTIONS = [
  option('', 'hub.format.any'), option('gguf', 'hub.format.gguf'), named('safetensors', 'Safetensors'), option('mlx', 'hub.format.mlx'),
];
export const LICENSE_OPTIONS = [
  option('', 'hub.license.any'), named('apache-2.0', 'Apache 2.0'), named('mit', 'MIT'),
  named('gemma', 'Gemma'), named('llama3.2', 'Llama 3.2'), named('cc-by-4.0', 'CC BY 4.0'),
];
export const SORT_OPTIONS = [
  option('', 'hub.sort.best'), option('trending', 'hub.sort.trending'), option('downloads', 'hub.sort.downloads'),
  option('likes', 'hub.sort.likes'), option('recent', 'hub.sort.recent'),
];

/** Whether anything other than the hardware toggle needs the Hub. */
export function needsHub(query: string, filters: HubFilters): boolean {
  return !!query.trim() || !!(filters.task || filters.size || filters.format || filters.license || filters.sort);
}

export function searchPath(query: string, filters: HubFilters): string {
  const params = new URLSearchParams();
  if (query.trim()) params.set('q', query.trim());
  for (const key of ['task', 'size', 'format', 'license', 'sort'] as const) if (filters[key]) params.set(key, filters[key]);
  if (!query.trim() && !filters.sort) params.set('sort', 'trending');
  return `/api/v1/model-imports/search/?${params}`;
}

/** Approximate bits per weight for common GGUF quantizations, from llama.cpp's published sizes. */
export const BITS_PER_WEIGHT: Record<string, number> = {
  IQ1_S: 1.6, IQ1_M: 1.8, IQ2_XXS: 2.1, IQ2_XS: 2.3, IQ2_S: 2.5, IQ2_M: 2.7, Q2_K: 2.6, Q2_K_XL: 3.0,
  IQ3_XXS: 3.1, IQ3_XS: 3.3, IQ3_S: 3.4, IQ3_M: 3.7, Q3_K_S: 3.5, Q3_K_M: 3.9, Q3_K_L: 4.3, Q3_K_XL: 4.4,
  IQ4_XS: 4.3, IQ4_NL: 4.5, Q4_0: 4.5, Q4_1: 5.0, Q4_K_S: 4.6, Q4_K_M: 4.9, Q4_K_XL: 5.1,
  Q5_0: 5.5, Q5_1: 6.0, Q5_K_S: 5.5, Q5_K_M: 5.7, Q5_K_XL: 5.9, Q6_K: 6.6, Q6_K_XL: 7.0,
  Q8_0: 8.5, Q8_K_XL: 9.5, F16: 16, BF16: 16, F32: 32,
};
const PREFERRED = ['Q4_K_M', 'Q4_K_XL', 'Q4_K_S', 'IQ4_XS', 'Q5_K_M', 'Q4_0', 'Q6_K', 'Q8_0', 'Q3_K_M'];

/** The quantization a newcomer should start with: Q4_K_M when offered, 16-bit for plain weights. */
export function defaultQuantization(quantizations: string[], format?: string): string {
  const found = PREFERRED.find(item => quantizations.includes(item));
  if (found) return found;
  if (quantizations.length) return quantizations.find(item => BITS_PER_WEIGHT[item] && BITS_PER_WEIGHT[item] <= 9) || quantizations[0];
  return format === 'gguf' ? 'Q4_K_M' : 'BF16';
}

const GIB = 1024 ** 3;

/** Memory to load the weights and a modest context: parameters × bits ÷ 8, plus 20% and 0.5 GiB. */
export function estimateRunBytes(parameters: number | null | undefined, quantization: string): number | null {
  const bits = BITS_PER_WEIGHT[quantization.toUpperCase()];
  if (!parameters || parameters <= 0 || !bits) return null;
  return Math.round(parameters * bits / 8 * 1.2 + 0.5 * GIB);
}

export interface Capacity { bytes: number; name: string; kind: 'accelerator' | 'host' }

/** The largest memory pool on a connected, fresh machine. Accelerator memory wins when it is reported. */
export function bestCapacity(targets: HardwareTarget[], now: number): Capacity | null {
  let best: Capacity | null = null;
  for (const target of targets) {
    const age = (now - target.observedAt) / 1000;
    if (!target.connected || !Number.isFinite(age) || age < 0 || age > target.maxAgeSeconds) continue;
    const accelerator = memoryBytes(target.acceleratorBytes), host = memoryBytes(target.hostBytes);
    const option: Capacity | null = accelerator ? { bytes: accelerator, name: target.name, kind: 'accelerator' } : host ? { bytes: host, name: target.name, kind: 'host' } : null;
    if (option && (!best || option.bytes > best.bytes)) best = option;
  }
  return best;
}

export type HubFit = 'fits' | 'tight' | 'too-big' | 'unknown';

export function hubFit(required: number | null, capacity: Capacity | null): HubFit {
  if (!required || !capacity) return 'unknown';
  if (required <= capacity.bytes * 0.75) return 'fits';
  if (required <= capacity.bytes) return 'tight';
  return 'too-big';
}

export const FIT_LABEL: Record<HubFit, string> = {
  get fits() { return t('hub.fit.fits'); }, get tight() { return t('hub.fit.tight'); },
  get 'too-big'() { return t('hub.fit.tooBig'); }, get unknown() { return t('hub.fit.unknown'); },
};
export const FIT_TONE: Record<HubFit, 'success' | 'caution' | 'error' | 'neutral'> = { fits: 'success', tight: 'caution', 'too-big': 'error', unknown: 'neutral' };

/** The format to plan for: GGUF when the repo offers it, else plain weights. */
export function plannedFormat(formats: string[]): string {
  return formats.includes('gguf') ? 'gguf' : formats.includes('mlx') && !formats.includes('safetensors') ? 'mlx' : 'safetensors';
}

export function modelFit(model: Pick<HubModel, 'parameters' | 'quantizations' | 'formats'>, capacity: Capacity | null) {
  const format = plannedFormat(model.formats);
  const quantization = defaultQuantization(model.quantizations, format);
  const required = estimateRunBytes(model.parameters, quantization);
  return { quantization, required, fit: hubFit(required, capacity) };
}

/** 8_190_735_360 → "8.2B"; 135_000_000 → "135M". */
export function compactParameters(count: number | null | undefined): string {
  if (!count || count <= 0) return '';
  if (count >= 1e9) return `${Number((count / 1e9).toFixed(count >= 1e10 ? 0 : 1))}B`;
  if (count >= 1e6) return `${Math.round(count / 1e6)}M`;
  return `${Math.round(count / 1e3)}K`;
}

/** 1_234_567 → "1.2M". */
export function compactCount(count: number | null | undefined): string {
  if (count == null || count < 0) return '–';
  if (count >= 1e6) return `${Number((count / 1e6).toFixed(1))}M`;
  if (count >= 1e3) return `${Number((count / 1e3).toFixed(1))}K`;
  return String(count);
}

/** 32_768 → "32K". */
export function compactTokens(tokens: number | null | undefined): string {
  if (!tokens || tokens <= 0) return '';
  return tokens >= 1024 ? `${Math.round(tokens / 1024)}K` : String(tokens);
}

export function compactContext(tokens: number | null | undefined): string {
  const size = compactTokens(tokens);
  return size ? t('hub.contextSize', { size }) : '';
}

export function relativeDate(iso: string | null | undefined, now = Date.now()): string {
  const time = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(time)) return '';
  const days = Math.floor((now - time) / 86400000);
  if (days < 1) return t('hub.date.today');
  if (days < 2) return t('hub.date.yesterday');
  if (days < 30) return tp('hub.date.days', days);
  if (days < 365) return tp('hub.date.months', Math.floor(days / 30));
  return tp('hub.date.years', Math.floor(days / 365));
}

export function licenseLabel(license: string | null | undefined): string {
  if (!license) return t('hub.license.none');
  return LICENSE_OPTIONS.find(item => item.value === license)?.label || license;
}

export function filterByFit<T extends Pick<HubModel, 'parameters' | 'quantizations' | 'formats'>>(models: T[], capacity: Capacity | null, enabled: boolean): T[] {
  if (!enabled || !capacity) return models;
  return models.filter(model => ['fits', 'tight'].includes(modelFit(model, capacity).fit));
}

/** A staff pick in the same shape as a Hub row, so both render through one card. */
export function pickAsHubModel(pick: StaffPick): HubModel {
  return { repo_id: pick.repo_id, revision: null, task: pick.task, license: pick.license, gated: !!pick.gated, downloads: null, likes: null,
    architecture: null, parameters: pick.parameters, context_length: pick.context_length ?? null, formats: [pick.recommended_format],
    quantizations: [], gguf_files: 0, base_model: null, last_modified: null };
}

/** What the import form needs to download a model picked in the hub. */
export interface ModelPreset { repo: string; revision?: string | null; name: string; format: string; filename?: string }
export interface HubSelection { model: HubModel; pick?: StaffPick }

/** GGUF picks the recommended quantization file; everything else downloads the plain weights. */
export function presetFor({ model, pick }: HubSelection): ModelPreset {
  const variants = model.gguf_variants || [];
  const wantsGguf = (pick?.recommended_format || (model.formats.includes('gguf') ? 'gguf' : '')) === 'gguf';
  const name = pick?.name || model.repo_id.split('/')[1];
  if (wantsGguf && variants.length) {
    const quant = defaultQuantization(variants.map(item => item.quantization), 'gguf');
    return { repo: model.repo_id, revision: model.revision, name: `${name} ${quant}`, format: 'gguf', filename: variants.find(item => item.quantization === quant)?.filename };
  }
  return { repo: model.repo_id, revision: model.revision, name, format: model.formats.includes('mlx') && !model.formats.includes('safetensors') ? 'mlx' : 'safetensors' };
}

export interface CardFile { filename: string; byte_size: number | null; kind: 'gguf' | 'weights' | 'config' | 'other'; quantization: string | null; importable: boolean }
export interface Benchmark { task: string | null; dataset: string | null; metric: string | null; value: number; verified: boolean }
export interface ModelCardData extends HubModel {
  tags: string[]; languages: string[]; datasets: string[]; files: CardFile[]; safetensors_bytes: number | null; import_limit_bytes: number;
  benchmarks: Benchmark[]; readme: string | null; readme_truncated: boolean; training_supported: boolean;
  gguf_variants?: { quantization: string; filename: string; byte_size?: number | null }[];
}

export interface DownloadOption {
  id: string; label: string; detail: string; format: 'gguf' | 'safetensors' | 'mlx'; filename?: string; quantization: string;
  byteSize: number | null; required: number | null; fit: HubFit; recommended: boolean; blocked: string;
}

/** Runtime memory from a known file size: the bytes plus 10% and 0.5 GiB for context. */
export function runBytesFromFile(byteSize: number | null | undefined): number | null {
  return byteSize && byteSize > 0 ? Math.round(byteSize * 1.1 + 0.5 * GIB) : null;
}

const QUALITY: [RegExp, MessageKey][] = [[/^(F16|BF16|F32)$/, 'hub.quality.full'], [/^Q8/, 'hub.quality.q8'], [/^Q6/, 'hub.quality.q6'],
  [/^Q5/, 'hub.quality.q5'], [/^(Q4|IQ4)/, 'hub.quality.q4'], [/^(Q3|IQ3)/, 'hub.quality.q3'], [/^(Q2|IQ2|IQ1)/, 'hub.quality.q2']];
export function quantizationDetail(quantization: string): string {
  const key = QUALITY.find(([pattern]) => pattern.test(quantization))?.[1];
  return key ? t(key) : t('hub.quality.other');
}

/** Every file a person can download from this repo, largest importable first, with fit and import-limit checks. */
export function downloadOptions(card: ModelCardData, capacity: Capacity | null): DownloadOption[] {
  const limit = card.import_limit_bytes;
  const tooLarge = (size: number | null) => size && size > limit ? t('hub.tooLarge', { limit: formatGiB(limit) }) : '';
  const variants = card.gguf_variants || [];
  const recommended = variants.length ? defaultQuantization(variants.map(item => item.quantization), 'gguf') : '';
  const options: DownloadOption[] = variants.map((item): DownloadOption => {
    const byteSize = item.byte_size ?? null;
    const required = runBytesFromFile(byteSize) ?? estimateRunBytes(card.parameters, item.quantization);
    return { id: item.filename, label: item.quantization, detail: quantizationDetail(item.quantization), format: 'gguf', filename: item.filename,
      quantization: item.quantization, byteSize, required, fit: hubFit(required, capacity), recommended: item.quantization === recommended, blocked: tooLarge(byteSize) };
  }).sort((a, b) => Number(!!a.blocked) - Number(!!b.blocked) || (b.byteSize ?? 0) - (a.byteSize ?? 0));
  if (card.formats.includes('safetensors') && card.safetensors_bytes) {
    const required = runBytesFromFile(card.safetensors_bytes);
    const format: DownloadOption['format'] = card.formats.includes('mlx') ? 'mlx' : 'safetensors';
    options.push({ id: format, label: format === 'mlx' ? t('hub.weights.mlx') : 'Safetensors', detail: format === 'mlx' ? t('hub.weights.mlxDetail') : t('hub.weights.original'),
      format, quantization: 'BF16', byteSize: card.safetensors_bytes, required, fit: hubFit(required, capacity), recommended: !variants.length, blocked: tooLarge(card.safetensors_bytes) });
  }
  if (options.some(item => item.recommended && item.blocked)) {
    for (const item of options) item.recommended = false;
    const usable = options.filter(item => !item.blocked);
    const best = usable.find(item => item.fit === 'fits') || usable[usable.length - 1];
    if (best) best.recommended = true;
  }
  return options;
}

export function formatGiB(bytes: number): string {
  return `${Number((bytes / GIB).toFixed(bytes >= 10 * GIB ? 0 : 1))} GiB`;
}

export function presetForOption(card: ModelCardData, option: DownloadOption, name?: string): ModelPreset {
  const base = name || card.repo_id.split('/')[1].replace(/-GGUF$/i, '');
  return option.format === 'gguf'
    ? { repo: card.repo_id, revision: card.revision, name: `${base} ${option.quantization}`, format: 'gguf', filename: option.filename }
    : { repo: card.repo_id, revision: card.revision, name: base, format: option.format };
}

/** Benchmark values as percentages when they look like fractions or percentages; other metrics stay raw. */
export function benchmarkScale(value: number): number | null {
  if (value >= 0 && value <= 1) return value * 100;
  if (value > 1 && value <= 100) return value;
  return null;
}

/** A stable tint per publisher, so the same lab always looks the same across picks and results. */
export function avatarTone(name: string) {
  let hash = 0;
  for (const char of name.toLowerCase()) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
  return String(hash % 4 + 1);
}
