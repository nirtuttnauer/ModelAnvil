/**
 * Block-stack specs for the visual decoder builder.
 *
 * This is the TypeScript mirror of the server's `modelanvil.runners.training.architecture` block
 * catalog and presets: one repeating cell of blocks plus the width, context and
 * repeat count that turn it into a decoder. The component renders from a
 * `BlockSpec` and emits a new one; nothing here owns state.
 */

export type BlockType = 'attention' | 'mlp' | 'ngram' | 'residual' | 'loop' | 'engram' | 'mtp';

export type AttentionKind = 'gqa' | 'sparse' | 'linear';
export type MlpKind = 'dense' | 'moe';
export type BlockKind = AttentionKind | MlpKind | 'ple' | 'gated' | 'repeat' | 'memory' | 'head';

export interface GqaAttentionBlock { type: 'attention'; kind: 'gqa'; heads: number; kv_heads: number; head_dim: number }
export interface SparseAttentionBlock { type: 'attention'; kind: 'sparse'; heads: number; kv_heads: number; head_dim: number; budget: number; indexer_heads: number; window?: number }
export interface LinearAttentionBlock { type: 'attention'; kind: 'linear'; heads: number; kv_heads: number; head_dim: number }
export interface DenseMlpBlock { type: 'mlp'; kind: 'dense'; intermediate: number }
export interface MoeMlpBlock { type: 'mlp'; kind: 'moe'; intermediate: number; experts: number; active_experts: number; shared_intermediate: number }
export interface PleNgramBlock { type: 'ngram'; kind: 'ple'; rows: number; dim: number; lookups: number }
export interface GatedResidualBlock { type: 'residual'; kind: 'gated'; branches: number; rank: number }
export interface RepeatLoopBlock { type: 'loop'; kind: 'repeat'; times: number }
export interface MemoryEngramBlock { type: 'engram'; kind: 'memory'; parameters: number }
export interface MtpHeadBlock { type: 'mtp'; kind: 'head'; parameters: number }

export type AttentionBlock = GqaAttentionBlock | SparseAttentionBlock | LinearAttentionBlock;
export type MlpBlock = DenseMlpBlock | MoeMlpBlock;
export type ArchitectureBlock = AttentionBlock | MlpBlock | PleNgramBlock | GatedResidualBlock | RepeatLoopBlock | MemoryEngramBlock | MtpHeadBlock;

/** One repeating cell plus the shape around it. Optional fields fall back to the server defaults. */
export interface BlockSpec {
  hidden: number;
  repeat: number;
  context: number;
  tied?: boolean;
  vocab?: number;
  loops?: number;
  blocks: ArchitectureBlock[];
  /** KV-sharing / cache geometry for DeepSeek-style hybrids. */
  encoder_layers?: number;
  kv_shared_layers?: number;
  kv_lora_rank?: number;
  qk_rope_dim?: number;
  kv_element_bytes?: number;
}

export const BLOCK_PRESETS = {
  'hammerhead-nano': {
    hidden: 256, repeat: 6, context: 256, tied: true, vocab: 256,
    blocks: [
      { type: 'attention', kind: 'gqa', heads: 8, kv_heads: 2, head_dim: 32 },
      { type: 'mlp', kind: 'dense', intermediate: 1024 },
    ],
  },
  'hammerhead-1b': {
    hidden: 2048, repeat: 20, context: 8192,
    blocks: [
      { type: 'attention', kind: 'gqa', heads: 16, kv_heads: 4, head_dim: 128 },
      { type: 'mlp', kind: 'dense', intermediate: 5376 },
    ],
  },
  'hammerhead-5b': {
    hidden: 3072, repeat: 40, context: 16384,
    blocks: [
      { type: 'attention', kind: 'gqa', heads: 24, kv_heads: 8, head_dim: 128 },
      { type: 'mlp', kind: 'dense', intermediate: 10240 },
    ],
  },
  'llama-dense': {
    hidden: 4096, repeat: 32, context: 8192,
    blocks: [
      { type: 'attention', kind: 'gqa', heads: 32, kv_heads: 8, head_dim: 128 },
      { type: 'mlp', kind: 'dense', intermediate: 14336 },
    ],
  },
  'qwen4-hybrid': {
    hidden: 2048, repeat: 10, context: 1_048_576, vocab: 248_320,
    blocks: [
      { type: 'attention', kind: 'linear', heads: 32, kv_heads: 16, head_dim: 128 },
      { type: 'mlp', kind: 'moe', intermediate: 512, experts: 256, active_experts: 8, shared_intermediate: 512 },
      { type: 'attention', kind: 'linear', heads: 32, kv_heads: 16, head_dim: 128 },
      { type: 'mlp', kind: 'moe', intermediate: 512, experts: 256, active_experts: 8, shared_intermediate: 512 },
      { type: 'attention', kind: 'linear', heads: 32, kv_heads: 16, head_dim: 128 },
      { type: 'mlp', kind: 'moe', intermediate: 512, experts: 256, active_experts: 8, shared_intermediate: 512 },
      { type: 'attention', kind: 'sparse', heads: 16, kv_heads: 2, head_dim: 256, budget: 2048, indexer_heads: 4 },
      { type: 'mlp', kind: 'moe', intermediate: 512, experts: 256, active_experts: 8, shared_intermediate: 512 },
      { type: 'residual', kind: 'gated', branches: 4, rank: 256 },
      { type: 'ngram', kind: 'ple', rows: 160_003_584, dim: 128, lookups: 16 },
      { type: 'mtp', kind: 'head', parameters: 860_000_000 },
    ],
  },
  'deepseek-v4-hybrid': {
    hidden: 7168, repeat: 40, context: 1_048_576,
    encoder_layers: 20, kv_shared_layers: 20, kv_lora_rank: 512, qk_rope_dim: 64, kv_element_bytes: 0.5,
    blocks: [
      { type: 'attention', kind: 'sparse', heads: 128, kv_heads: 128, head_dim: 192, budget: 512, window: 4096, indexer_heads: 32 },
      { type: 'mlp', kind: 'moe', intermediate: 2048, experts: 384, active_experts: 6, shared_intermediate: 2048 },
      { type: 'engram', kind: 'memory', parameters: 196_000_000_000 },
    ],
  },
  'astra-looped': {
    hidden: 4096, repeat: 32, loops: 2, context: 131_072,
    blocks: [
      { type: 'attention', kind: 'gqa', heads: 32, kv_heads: 8, head_dim: 128 },
      { type: 'mlp', kind: 'dense', intermediate: 14336 },
    ],
  },
} satisfies Record<string, BlockSpec>;

export type BlockPresetName = keyof typeof BLOCK_PRESETS;

const PRESET_LABELS: Record<string, string> = {
  'hammerhead-nano': 'Hammerhead nano',
  'hammerhead-1b': 'Hammerhead 1B',
  'hammerhead-5b': 'Hammerhead 5B',
  'llama-dense': 'Dense decoder (Llama-style)',
  'qwen4-hybrid': 'Qwen4-style hybrid (MoE)',
  'deepseek-v4-hybrid': 'DeepSeek-V4.1-style hybrid (MoE)',
  'astra-looped': 'Looped decoder (Astra-style)',
};

/** Human label for a preset key, falling back to a title-cased slug. */
export function presetLabel(name: string): string {
  if (PRESET_LABELS[name]) return PRESET_LABELS[name];
  return name.split(/[-_]/).filter(Boolean)
    .map((word, index) => (index === 0 ? word.charAt(0).toUpperCase() + word.slice(1) : word))
    .join(' ');
}

/** Numeric fields a block can carry. Catalog entries name the ones their kind uses. */
export type BlockNumberKey =
  | 'heads' | 'kv_heads' | 'head_dim' | 'budget' | 'indexer_heads' | 'window'
  | 'intermediate' | 'experts' | 'active_experts' | 'shared_intermediate'
  | 'rows' | 'dim' | 'lookups' | 'branches' | 'rank' | 'times' | 'parameters';

export interface BlockField { key: BlockNumberKey; label: string; min?: number }
export interface BlockKindMeta { label: string; fields: readonly BlockField[] }
export interface BlockTypeMeta { label: string; kinds: Record<string, BlockKindMeta> }

export const BLOCK_CATALOG: Record<BlockType, BlockTypeMeta> = {
  attention: { label: 'Attention', kinds: {
    gqa: { label: 'Dense attention (GQA)', fields: [
      { key: 'heads', label: 'Heads' }, { key: 'kv_heads', label: 'KV heads' }, { key: 'head_dim', label: 'Head width' },
    ] },
    sparse: { label: 'Sparse attention (QSA / CSA2)', fields: [
      { key: 'heads', label: 'Heads' }, { key: 'kv_heads', label: 'KV heads' }, { key: 'head_dim', label: 'Head width' },
      { key: 'budget', label: 'Attention budget', min: 0 }, { key: 'indexer_heads', label: 'Indexer heads', min: 0 },
      { key: 'window', label: 'Sliding window', min: 0 },
    ] },
    linear: { label: 'Linear attention (Gated DeltaNet)', fields: [
      { key: 'heads', label: 'Heads' }, { key: 'kv_heads', label: 'KV heads' }, { key: 'head_dim', label: 'Head width' },
    ] },
  } },
  mlp: { label: 'Feed-forward', kinds: {
    dense: { label: 'Dense SwiGLU', fields: [{ key: 'intermediate', label: 'Intermediate width' }] },
    moe: { label: 'Mixture of experts', fields: [
      { key: 'intermediate', label: 'Expert width' }, { key: 'experts', label: 'Experts' },
      { key: 'active_experts', label: 'Active experts' }, { key: 'shared_intermediate', label: 'Shared width', min: 0 },
    ] },
  } },
  ngram: { label: 'N-gram embedding', kinds: {
    ple: { label: 'Per-layer n-gram table', fields: [
      { key: 'rows', label: 'Table rows', min: 0 }, { key: 'dim', label: 'Embedding width' }, { key: 'lookups', label: 'Lookups' },
    ] },
  } },
  residual: { label: 'Gated residual', kinds: {
    gated: { label: 'Multi-lane residual', fields: [{ key: 'branches', label: 'Branches' }, { key: 'rank', label: 'Rank', min: 0 }] },
  } },
  loop: { label: 'Loop', kinds: {
    repeat: { label: 'Run this stack again (shared weights)', fields: [{ key: 'times', label: 'Loop passes' }] },
  } },
  engram: { label: 'Engram memory', kinds: {
    memory: { label: 'Sparse conditional memory', fields: [{ key: 'parameters', label: 'Parameters', min: 0 }] },
  } },
  mtp: { label: 'Multi-token prediction', kinds: {
    head: { label: 'MTP head', fields: [{ key: 'parameters', label: 'Parameters', min: 0 }] },
  } },
};

export const BLOCK_TYPES: readonly BlockType[] = ['attention', 'mlp', 'ngram', 'residual', 'loop', 'engram', 'mtp'];

/** Read a numeric field from any block variant; 0 when this kind does not carry it. */
export function blockNumber(block: ArchitectureBlock, key: BlockNumberKey): number {
  const values = block as unknown as Partial<Record<BlockNumberKey, number>>;
  return values[key] ?? 0;
}

/** Replace one numeric field without losing the block's discriminant. */
export function setBlockNumber(block: ArchitectureBlock, key: BlockNumberKey, value: number): ArchitectureBlock {
  return { ...block, [key]: value } as ArchitectureBlock;
}

/** A new block of `type`/`kind` with defaults sized for `hidden`. */
export function createBlock(type: BlockType, kind: BlockKind, hidden = 256): ArchitectureBlock {
  const headDim = hidden > 0 && hidden % 8 === 0 ? hidden / 8 : 32;
  if (type === 'attention') {
    if (kind === 'sparse') return { type: 'attention', kind: 'sparse', heads: 8, kv_heads: 2, head_dim: headDim, budget: 512, indexer_heads: 2, window: 0 };
    if (kind === 'linear') return { type: 'attention', kind: 'linear', heads: 8, kv_heads: 4, head_dim: headDim };
    return { type: 'attention', kind: 'gqa', heads: 8, kv_heads: 2, head_dim: headDim };
  }
  if (type === 'mlp') {
    return kind === 'moe'
      ? { type: 'mlp', kind: 'moe', intermediate: 512, experts: 8, active_experts: 2, shared_intermediate: 0 }
      : { type: 'mlp', kind: 'dense', intermediate: 1024 };
  }
  if (type === 'ngram') return { type: 'ngram', kind: 'ple', rows: 1_000_000, dim: 128, lookups: 16 };
  if (type === 'residual') return { type: 'residual', kind: 'gated', branches: 2, rank: 64 };
  if (type === 'loop') return { type: 'loop', kind: 'repeat', times: 2 };
  if (type === 'engram') return { type: 'engram', kind: 'memory', parameters: 0 };
  return { type: 'mtp', kind: 'head', parameters: 0 };
}

/** Switch a block's kind, keeping every numeric field the new kind also uses. */
export function retypeBlock(block: ArchitectureBlock, kind: BlockKind, hidden = 256): ArchitectureBlock {
  const next = createBlock(block.type, kind, hidden);
  const previous = block as unknown as Partial<Record<BlockNumberKey, number>>;
  const fields = BLOCK_CATALOG[next.type]?.kinds[next.kind]?.fields ?? [];
  return fields.reduce<ArchitectureBlock>((current, field) => {
    const value = previous[field.key];
    return typeof value === 'number' ? setBlockNumber(current, field.key, value) : current;
  }, next);
}

export function blockKindLabel(block: ArchitectureBlock): string {
  return BLOCK_CATALOG[block.type]?.kinds[block.kind]?.label ?? block.kind;
}

export function blockLabel(block: ArchitectureBlock): string {
  return `${BLOCK_CATALOG[block.type]?.label ?? block.type} · ${blockKindLabel(block)}`;
}

/** How many attention blocks one pass of the cell contains; each is one transformer layer. */
export function attentionBlockCount(spec: BlockSpec): number {
  return spec.blocks.filter(block => block.type === 'attention').length;
}

/** Top-level `loops` multiplied by every loop block's pass count. */
export function effectiveLoops(spec: BlockSpec): number {
  return spec.blocks.reduce((total, block) => (block.type === 'loop' ? total * block.times : total), spec.loops ?? 1);
}

export function layerCount(spec: BlockSpec): number {
  return spec.repeat * attentionBlockCount(spec);
}

/** Head count of the first attention block, the value the training API records. */
export function specHeads(spec: BlockSpec): number {
  const attention = spec.blocks.find((block): block is AttentionBlock => block.type === 'attention');
  return attention ? attention.heads : 8;
}

/** The three fields the scratch-pretraining payload carries, derived from the stack. */
export function architectureFields(spec: BlockSpec): { n_layer: number; n_head: number; n_embd: number } {
  return { n_layer: layerCount(spec), n_head: specHeads(spec), n_embd: spec.hidden };
}

export function applicationCount(spec: BlockSpec): number {
  return layerCount(spec) * effectiveLoops(spec);
}

/** Everything that would make the server reject the stack, in plain language. */
export function validateBlockSpec(spec: BlockSpec): string[] {
  const errors: string[] = [];
  if (!Number.isFinite(spec.hidden) || spec.hidden <= 0) errors.push('Set a positive hidden width.');
  if (!Number.isFinite(spec.repeat) || spec.repeat < 1) errors.push('Repeat the block stack at least once.');
  if (!Number.isFinite(spec.context) || spec.context < 1) errors.push('Set a positive context length.');
  if (!spec.blocks.length) errors.push('Add at least one block to the stack.');
  const attention = spec.blocks.filter((block): block is AttentionBlock => block.type === 'attention');
  const feedForward = spec.blocks.filter((block): block is MlpBlock => block.type === 'mlp');
  if (!attention.length) errors.push('Add at least one attention block.');
  if (!feedForward.length) errors.push('Add at least one feed-forward block.');
  const reference = attention.find(block => block.kind !== 'linear') ?? attention[0];
  if (reference) {
    const heads = blockNumber(reference, 'heads');
    const kvHeads = blockNumber(reference, 'kv_heads');
    if (heads < 1) errors.push('Every attention block needs at least one head.');
    else if (spec.hidden % heads !== 0) errors.push(`Hidden width ${spec.hidden} must divide evenly by ${heads} heads.`);
    if (kvHeads < 1) errors.push('Every attention block needs at least one KV head.');
    else if (heads % kvHeads !== 0) errors.push(`${heads} heads must divide evenly by ${kvHeads} KV heads.`);
  }
  if (feedForward.some(block => block.kind === 'moe' && block.active_experts > block.experts)) errors.push('Active experts cannot exceed the expert count.');
  return [...new Set(errors)];
}

/** Key order does not matter when deciding whether a spec still equals a preset. */
export function specsEqual(a: BlockSpec, b: BlockSpec): boolean {
  return equalValue(a, b);
}

function equalValue(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((item, index) => equalValue(item, b[index]));
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const left = a as Record<string, unknown>;
    const right = b as Record<string, unknown>;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length
      && keys.every(key => Object.prototype.hasOwnProperty.call(right, key) && equalValue(left[key], right[key]));
  }
  return false;
}

/** Deep copy so editing a preset never mutates the shipped object. */
export function cloneBlockSpec(spec: BlockSpec): BlockSpec {
  return JSON.parse(JSON.stringify(spec)) as BlockSpec;
}
