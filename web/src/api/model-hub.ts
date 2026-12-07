import { memoryBytes, type HardwareTarget } from './model-hardware.ts';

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

export interface HubFilters { task: string; size: string; format: string; license: string; sort: string; fits: boolean }
export const EMPTY_FILTERS: HubFilters = { task: '', size: '', format: '', license: '', sort: '', fits: false };

export const TASK_OPTIONS = [
  { value: '', label: 'Any task' }, { value: 'text-generation', label: 'Chat & text' }, { value: 'image-text-to-text', label: 'Vision chat' },
  { value: 'feature-extraction', label: 'Embeddings' }, { value: 'text-classification', label: 'Classification' },
  { value: 'automatic-speech-recognition', label: 'Speech to text' }, { value: 'text-to-speech', label: 'Text to speech' },
];
export const SIZE_OPTIONS = [
  { value: '', label: 'Any size' }, { value: 'tiny', label: 'Under 1B' }, { value: 'small', label: '1–4B' },
  { value: 'medium', label: '4–14B' }, { value: 'large', label: 'Over 14B' },
];
export const FORMAT_OPTIONS = [
  { value: '', label: 'Any format' }, { value: 'gguf', label: 'GGUF (quantized)' }, { value: 'safetensors', label: 'Safetensors' }, { value: 'mlx', label: 'MLX (Apple)' },
];
export const LICENSE_OPTIONS = [
  { value: '', label: 'Any licence' }, { value: 'apache-2.0', label: 'Apache 2.0' }, { value: 'mit', label: 'MIT' },
  { value: 'gemma', label: 'Gemma' }, { value: 'llama3.2', label: 'Llama 3.2' }, { value: 'cc-by-4.0', label: 'CC BY 4.0' },
];
export const SORT_OPTIONS = [
  { value: '', label: 'Best match' }, { value: 'trending', label: 'Trending' }, { value: 'downloads', label: 'Most downloaded' },
  { value: 'likes', label: 'Most liked' }, { value: 'recent', label: 'Recently updated' },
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

export const FIT_LABEL: Record<HubFit, string> = { fits: 'Fits your hardware', tight: 'Tight fit', 'too-big': 'Too big', unknown: 'Fit unknown' };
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

export function compactContext(tokens: number | null | undefined): string {
  if (!tokens || tokens <= 0) return '';
  return tokens >= 1024 ? `${Math.round(tokens / 1024)}K context` : `${tokens} context`;
}

export function relativeDate(iso: string | null | undefined, now = Date.now()): string {
  const time = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(time)) return '';
  const days = Math.floor((now - time) / 86400000);
  if (days < 1) return 'today';
  if (days < 2) return 'yesterday';
  if (days < 30) return `${days} days ago`;
  if (days < 365) return `${Math.floor(days / 30)} mo ago`;
  return `${Math.floor(days / 365)} yr ago`;
}

export function licenseLabel(license: string | null | undefined): string {
  if (!license) return 'Licence not listed';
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

const QUALITY: [RegExp, string][] = [[/^(F16|BF16|F32)$/, 'Full quality, largest'], [/^Q8/, 'Near full quality'], [/^Q6/, 'Very high quality'],
  [/^Q5/, 'High quality'], [/^(Q4|IQ4)/, 'Balanced, recommended for most machines'], [/^(Q3|IQ3)/, 'Smaller, some quality loss'], [/^(Q2|IQ2|IQ1)/, 'Smallest, noticeable quality loss']];
export function quantizationDetail(quantization: string): string {
  return QUALITY.find(([pattern]) => pattern.test(quantization))?.[1] || 'Quantized weights';
}

/** Every file a person can download from this repo, largest importable first, with fit and import-limit checks. */
export function downloadOptions(card: ModelCardData, capacity: Capacity | null): DownloadOption[] {
  const limit = card.import_limit_bytes;
  const tooLarge = (size: number | null) => size && size > limit ? `Larger than the ${formatGiB(limit)} import limit` : '';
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
    options.push({ id: format, label: format === 'mlx' ? 'MLX weights' : 'Safetensors', detail: format === 'mlx' ? 'Apple silicon weights' : 'Original weights. Needed for fine-tuning',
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
