import { ArrowDown, ArrowUp, Plus, Trash2 } from 'lucide-react';
import type { CSSProperties } from 'react';
import { Button, Checkbox, Disclosure, Notice, Section, Select, TextControl } from '../ui';
import {
  BLOCK_CATALOG, BLOCK_PRESETS, BLOCK_TYPES, applicationCount, blockLabel, blockNumber,
  cloneBlockSpec, createBlock, effectiveLoops, layerCount, presetLabel, retypeBlock,
  setBlockNumber, specsEqual, validateBlockSpec,
  type ArchitectureBlock, type BlockKind, type BlockSpec, type BlockType,
} from '../../api/architecture-blocks';

const gridRow: CSSProperties = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 'var(--space-12)' };
const stack: CSSProperties = { display: 'grid', gap: 'var(--space-16)' };
const card: CSSProperties = { display: 'grid', gap: 'var(--space-12)', padding: 'var(--space-16)', border: '1px solid var(--border)', borderRadius: 'var(--radius-control)', background: 'var(--surface-subtle)' };
const cardHead: CSSProperties = { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 'var(--space-8)' };
const buttonRow: CSSProperties = { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 'var(--space-8)' };
const blockList: CSSProperties = { listStyle: 'none', margin: 0, padding: 0, display: 'grid', gap: 'var(--space-12)' };
const paletteGroup: CSSProperties = { display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 'var(--space-8)' };

/** A Scratch-like stack of decoder blocks: edit one repeating cell, emit the whole spec. */
export function ArchitectureBuilder({ value, onChange, presets = BLOCK_PRESETS }: {
  value: BlockSpec;
  onChange(next: BlockSpec): void;
  presets?: Record<string, BlockSpec>;
}) {
  const errors = validateBlockSpec(value);
  const attention = value.blocks.filter(block => block.type === 'attention').length;
  const layers = layerCount(value);
  const loops = effectiveLoops(value);
  const applications = applicationCount(value);
  const preset = Object.keys(presets).find(name => specsEqual(presets[name], value)) ?? '';

  const update = (patch: Partial<BlockSpec>) => onChange({ ...value, ...patch });
  const replaceBlock = (index: number, block: ArchitectureBlock) =>
    onChange({ ...value, blocks: value.blocks.map((item, position) => (position === index ? block : item)) });
  const moveBlock = (index: number, delta: number) => {
    const target = index + delta;
    if (target < 0 || target >= value.blocks.length) return;
    const blocks = [...value.blocks];
    [blocks[index], blocks[target]] = [blocks[target], blocks[index]];
    onChange({ ...value, blocks });
  };
  const removeBlock = (index: number) => onChange({ ...value, blocks: value.blocks.filter((_, position) => position !== index) });
  const addBlock = (type: BlockType, kind: BlockKind) => onChange({ ...value, blocks: [...value.blocks, createBlock(type, kind, value.hidden)] });

  return <Section title="Architecture builder" description="Connect blocks into one repeating cell, then choose how many times it repeats." className="training-full">
    <div style={stack}>
      <Select label="Start from a preset" hint="Presets fill the cell, width and context; every block stays editable." value={preset}
        options={[{ value: '', label: 'Choose a preset…', disabled: true }, ...Object.keys(presets).map(name => ({ value: name, label: presetLabel(name) }))]}
        onChange={event => { const chosen = presets[event.target.value]; if (chosen) onChange(cloneBlockSpec(chosen)); }} />

      <div style={gridRow}>
        <TextControl label="Hidden width" type="number" min="1" step="1" value={positiveText(value.hidden)} onChange={event => update({ hidden: toNumber(event.target.value) })} />
        <TextControl label="Repeat" type="number" min="1" step="1" value={positiveText(value.repeat)} onChange={event => update({ repeat: toNumber(event.target.value) })} />
        <TextControl label="Context" type="number" min="1" step="1" value={positiveText(value.context)} onChange={event => update({ context: toNumber(event.target.value) })} />
      </div>

      <div style={buttonRow}>
        <Checkbox label="Tie embedding and output weights" checked={value.tied ?? false} onChange={event => update({ tied: event.target.checked })} />
        <TextControl label="Vocabulary" type="number" min="1" step="1" placeholder="Model default" value={value.vocab === undefined ? '' : String(value.vocab)}
          onChange={event => {
            const next = { ...value };
            if (event.target.value.trim() === '') delete next.vocab;
            else next.vocab = toNumber(event.target.value);
            onChange(next);
          }} />
      </div>

      <p className="muted" role="status">
        <strong>{layers}</strong> {layers === 1 ? 'layer' : 'layers'} = {value.repeat} {value.repeat === 1 ? 'repeat' : 'repeats'} × {attention} attention {attention === 1 ? 'block' : 'blocks'}
        {' · '}<strong>{applications}</strong> {applications === 1 ? 'application' : 'applications'} = {layers} {layers === 1 ? 'layer' : 'layers'} × {loops} {loops === 1 ? 'loop' : 'loops'}
      </p>

      {errors.length > 0 && <Notice tone="error" role="alert">
        <strong>This stack is not ready yet</strong>
        <ul style={{ margin: 'var(--space-6) 0 0', paddingInlineStart: '1.2em' }}>{errors.map(error => <li key={error}>{error}</li>)}</ul>
      </Notice>}

      <div style={stack}>
        <div>
          <h3>Repeating cell</h3>
          <p className="muted">Each attention block is one transformer layer; feed-forward, n-gram and residual blocks attach to those layers.</p>
        </div>
        {value.blocks.length === 0
          ? <p className="muted">No blocks yet. Add an attention block and a feed-forward block to start.</p>
          : <ol aria-label="Block stack" style={blockList}>
            {value.blocks.map((block, index) => {
              const meta = BLOCK_CATALOG[block.type];
              const kindMeta = meta.kinds[block.kind];
              const name = `${meta.label} block ${index + 1}`;
              return <li key={`${block.type}-${index}`}>
                <article aria-label={blockLabel(block)} style={card}>
                  <header style={cardHead}>
                    <strong style={{ flex: '1 1 200px' }}>{index + 1}. {meta.label} <span className="muted">· {kindMeta.label}</span></strong>
                    <Button type="button" variant="quiet" size="sm" icon aria-label={`Move ${name} up`} title="Move up" disabled={index === 0} onClick={() => moveBlock(index, -1)}>
                      <ArrowUp size={16} aria-hidden="true" />
                    </Button>
                    <Button type="button" variant="quiet" size="sm" icon aria-label={`Move ${name} down`} title="Move down" disabled={index === value.blocks.length - 1} onClick={() => moveBlock(index, 1)}>
                      <ArrowDown size={16} aria-hidden="true" />
                    </Button>
                    <Button type="button" variant="quiet" size="sm" icon aria-label={`Remove ${name}`} title="Remove" onClick={() => removeBlock(index)}>
                      <Trash2 size={16} aria-hidden="true" />
                    </Button>
                  </header>
                  <div style={gridRow}>
                    <Select label="Kind" value={block.kind} onChange={event => replaceBlock(index, retypeBlock(block, event.target.value as BlockKind, value.hidden))}
                      options={Object.entries(meta.kinds).map(([kind, entry]) => ({ value: kind, label: entry.label }))} />
                    {kindMeta.fields.map(field => <TextControl key={field.key} label={field.label} type="number" min={field.min ?? 1} step="1"
                      value={String(blockNumber(block, field.key))}
                      onChange={event => replaceBlock(index, setBlockNumber(block, field.key, toNumber(event.target.value)))} />)}
                  </div>
                </article>
              </li>;
            })}
          </ol>}
      </div>

      <div style={stack}>
        <h3>Add a block</h3>
        {BLOCK_TYPES.map(type => <div key={type} style={paletteGroup} role="group" aria-label={`Add ${BLOCK_CATALOG[type].label.toLowerCase()} block`}>
          <span className="muted">{BLOCK_CATALOG[type].label}</span>
          {Object.entries(BLOCK_CATALOG[type].kinds).map(([kind, entry]) => <Button key={kind} type="button" size="sm"
            aria-label={`Add ${BLOCK_CATALOG[type].label}: ${entry.label}`} onClick={() => addBlock(type, kind as BlockKind)}>
            <Plus size={14} aria-hidden="true" />{entry.label}
          </Button>)}
        </div>)}
      </div>

      <Disclosure summary="JSON preview" variant="quiet">
        <pre style={{ margin: 0, overflowX: 'auto' }}>{JSON.stringify(value, null, 2)}</pre>
      </Disclosure>
    </div>
  </Section>;
}

function toNumber(text: string): number {
  if (text.trim() === '') return 0;
  const parsed = Number(text);
  return Number.isFinite(parsed) ? parsed : 0;
}

/** Keep a cleared number input empty instead of snapping it to "0" while the user types. */
function positiveText(value: number): string {
  return value > 0 ? String(value) : '';
}
